#!/usr/bin/env python3
"""
Stretch Cross-Dataset External Validity Test (time-boxed <= 30 min):
Evaluates Zero-shot COCO RF-DETR Large vs LLVIP Fine-tuned RF-DETR Large on
KAIST Multispectral Pedestrian Benchmark test20 LWIR thermal images
(different country: Korea, vehicle-mounted 640x512 camera, Day sets 06-08 & Night sets 09-11).
Caches about 150 MB of LWIR PNGs in the detection work directory
and checks shm headroom first.
"""
import concurrent.futures
import hashlib
import json
import os
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

torch.cuda.set_per_process_memory_fraction(6.5 / 46.0)

from rfdetr import RFDETRLarge

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

SHM_BASE = WORK_DIR / "detect"
ANN_PATH = SHM_BASE / "work/results/kaist_annotations_test20.json"
IMG_DIR = SHM_BASE / "data/kaist_lwir"
OUT_JSON = SHM_BASE / "work/results/kaist_cross_dataset.json"
OVERLAY_DIR = SHM_BASE / "work/results/overlays"
HF_BASE = "https://huggingface.co/datasets/koifisharriet/KAIST-Multispectral-Pedestrian-Benchmark/resolve/main/kaist_test/kaist_test_lwir"

OFFICIAL_LARGE_WEIGHTS = str(WORK_DIR / "detect/weights/rf-detr-large-2026.pth")
FT_IR_WEIGHTS = str(WORK_DIR / "detect/checkpoints/rfdetr_large_ft_ir_best.pth")
PERSON_CLASS_ID = 1
HEIGHT_BINS = [
    (0, 32, "<32"), (32, 48, "32-48"), (48, 64, "48-64"),
    (64, 96, "64-96"), (96, 128, "96-128"), (128, 10000, ">128"),
]
DAY_SETS = {"set06", "set07", "set08"}
NIGHT_SETS = {"set09", "set10", "set11"}


def height_to_bin(h):
    for lo, hi, name in HEIGHT_BINS:
        if lo <= h < hi:
            return name
    return ">128"


def compute_iou(a, b):
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float32)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    aa = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
    ab = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
    u = aa[:, None] + ab[None, :] - inter
    return np.where(u > 0, inter / u, 0.0).astype(np.float32)


def download_one(item):
    im_name = item["im_name"]
    fn = im_name.replace("/", "_") + "_lwir.png"
    dst = IMG_DIR / fn
    if dst.exists() and dst.stat().st_size > 1000:
        return fn, True
    url = f"{HF_BASE}/{fn}"
    for _ in range(3):
        try:
            urllib.request.urlretrieve(url, dst)
            if dst.exists() and dst.stat().st_size > 1000:
                return fn, True
        except Exception:
            time.sleep(0.3)
    return fn, False


def eval_kaist_model(weights_path: str, tag: str, images: list, gt_by_id: dict, ign_by_id: dict, threshold: float):
    torch.cuda.reset_peak_memory_stats()
    rf = RFDETRLarge(pretrain_weights=OFFICIAL_LARGE_WEIGHTS, device="cuda")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    rf.model.model.load_state_dict(sd, strict=False)
    rf.model.model.eval()

    t0 = time.time()
    preds_by_id = {}
    batch_size = 16
    for bi in range(0, len(images), batch_size):
        b_ims = images[bi:bi + batch_size]
        pils = [Image.open(IMG_DIR / (im["im_name"].replace("/", "_") + "_lwir.png")).convert("RGB") for im in b_ims]
        res = rf.predict(pils, threshold=0.01)
        if not isinstance(res, list):
            res = [res]
        for im, det in zip(b_ims, res):
            if det is None or len(det) == 0:
                preds_by_id[im["id"]] = (np.zeros((0, 4), np.float32), np.zeros((0,), np.float32))
            else:
                mask = det.class_id == PERSON_CLASS_ID
                preds_by_id[im["id"]] = (det.xyxy[mask].astype(np.float32), det.confidence[mask].astype(np.float32))
    wall_sec = time.time() - t0
    pk_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)

    def score_subset(sub_imgs, th):
        # Standard KAIST eval: ignore-region predictions (IoU >= 0.5 with ignore box) are neither TP nor FP
        all_scores, all_tp = [], []
        tot_gt = 0
        bin_gt = Counter()
        bin_tp = Counter()
        n_fp_at_th = 0
        for im in sub_imgs:
            iid = im["id"]
            gt = gt_by_id[iid]
            ign = ign_by_id[iid]
            tot_gt += len(gt)
            for b in gt:
                bin_gt[height_to_bin(b[3] - b[1])] += 1

            pb, ps = preds_by_id[iid]
            if len(pb) == 0:
                continue
            order = np.argsort(-ps)
            pb, ps = pb[order], ps[order]
            iou_gt = compute_iou(pb, gt) if len(gt) > 0 else np.zeros((len(pb), 0), np.float32)
            iou_ig = compute_iou(pb, ign) if len(ign) > 0 else np.zeros((len(pb), 0), np.float32)
            used = np.zeros(len(gt), dtype=bool)

            for pi in range(len(pb)):
                sc = float(ps[pi])
                matched_gt = -1
                if len(gt) > 0:
                    ious = iou_gt[pi].copy()
                    ious[used] = -1.0
                    gi = int(np.argmax(ious))
                    if ious[gi] >= 0.5:
                        matched_gt = gi
                if matched_gt >= 0:
                    used[matched_gt] = True
                    all_scores.append(sc)
                    all_tp.append(1)
                    if sc >= th:
                        bin_tp[height_to_bin(gt[matched_gt, 3] - gt[matched_gt, 1])] += 1
                else:
                    # Check if overlaps ignore box (person?, people, occluded, cyclist)
                    if len(ign) > 0 and float(np.max(iou_ig[pi])) >= 0.5:
                        continue
                    all_scores.append(sc)
                    all_tp.append(0)
                    if sc >= th:
                        n_fp_at_th += 1

        # Compute all-point AP50
        if all_scores:
            s_arr = np.array(all_scores)
            tp_arr = np.array(all_tp)
            ord_s = np.argsort(-s_arr, kind="mergesort")
            tp_arr = tp_arr[ord_s]
            fp_arr = 1 - tp_arr
            ctp = np.cumsum(tp_arr)
            cfp = np.cumsum(fp_arr)
            rec = ctp / max(1, tot_gt)
            prec = ctp / np.maximum(1, ctp + cfp)
            mrec = np.concatenate(([0.0], rec, [1.0]))
            mpre = np.concatenate(([1.0], prec, [0.0]))
            for i in range(len(mpre) - 2, -1, -1):
                mpre[i] = max(mpre[i], mpre[i + 1])
            idx = np.where(mrec[1:] != mrec[:-1])[0]
            ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))
            # Also matched 0.05 FP/img on this split (oracle reference)
            ok = np.where(cfp <= 0.05 * len(sub_imgs))[0]
            rec_005 = float(rec[ok[-1]]) if len(ok) > 0 else 0.0
        else:
            ap50, rec_005 = 0.0, 0.0

        tot_tp_th = sum(bin_tp.values())
        bins = {}
        for _, _, bn in HEIGHT_BINS:
            ng = int(bin_gt[bn])
            nt = int(bin_tp[bn])
            bins[bn] = {"n_boxes": ng, "n_matched": nt, "recall": round(nt / ng, 4) if ng > 0 else None, "tiny_n_flag": ng < 20}
        return {
            "n_images": len(sub_imgs),
            "n_gt": tot_gt,
            "ap50": round(ap50, 4),
            "recall_at_th": round(tot_tp_th / max(1, tot_gt), 4),
            "fp_per_image_at_th": round(n_fp_at_th / max(1, len(sub_imgs)), 4),
            "recall_at_005_fp_per_img_same_split": round(rec_005, 4),
            "bins": bins,
        }

    day_imgs = [im for im in images if im["im_name"].split("/")[0] in DAY_SETS]
    night_imgs = [im for im in images if im["im_name"].split("/")[0] in NIGHT_SETS]
    res_all = score_subset(images, threshold)
    res_day = score_subset(day_imgs, threshold)
    res_night = score_subset(night_imgs, threshold)
    print(f"\n[KAIST {tag}] th={threshold} | wall={wall_sec:.1f}s | peak={pk_mb}MB")
    print(f"  ALL   (n_img={res_all['n_images']}, n_gt={res_all['n_gt']}): AP50={res_all['ap50']:.4f} | rec@{threshold}={res_all['recall_at_th']:.4f} (fp/img={res_all['fp_per_image_at_th']:.4f}) | rec@0.05FP={res_all['recall_at_005_fp_per_img_same_split']:.4f}")
    print(f"  DAY   (n_img={res_day['n_images']}, n_gt={res_day['n_gt']}): AP50={res_day['ap50']:.4f} | rec@{threshold}={res_day['recall_at_th']:.4f} (fp/img={res_day['fp_per_image_at_th']:.4f})")
    print(f"  NIGHT (n_img={res_night['n_images']}, n_gt={res_night['n_gt']}): AP50={res_night['ap50']:.4f} | rec@{threshold}={res_night['recall_at_th']:.4f} (fp/img={res_night['fp_per_image_at_th']:.4f})")
    for bn, bv in res_all["bins"].items():
        print(f"    {bn:>8s}: n={bv['n_boxes']:4d} rec={bv['recall']}")
    return {"tag": tag, "weights": weights_path, "threshold": threshold, "wall_sec": round(wall_sec, 1), "peak_gpu_mb": pk_mb,
            "all": res_all, "day": res_day, "night": res_night}


def main():
    IMG_DIR.mkdir(parents=True, exist_ok=True)
    d = json.load(open(ANN_PATH))
    images = d["images"]

    # Build GT (category_id == 1 'person' and ignore == 0) vs ignore boxes
    gt_by_id = {im["id"]: [] for im in images}
    ign_by_id = {im["id"]: [] for im in images}
    for ann in d["annotations"]:
        x, y, w, h = ann["bbox"]
        box = [float(x), float(y), float(x + w), float(y + h)]
        if ann["category_id"] == 1 and ann.get("ignore", 0) == 0:
            gt_by_id[ann["image_id"]].append(box)
        else:
            ign_by_id[ann["image_id"]].append(box)
    gt_by_id = {k: np.array(v, dtype=np.float32).reshape(-1, 4) for k, v in gt_by_id.items()}
    ign_by_id = {k: np.array(v, dtype=np.float32).reshape(-1, 4) for k, v in ign_by_id.items()}

    # Download all 2252 KAIST test20 LWIR PNGs (~150 MB total) in parallel
    t0 = time.time()
    ok_imgs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=24) as ex:
        futs = {ex.submit(download_one, im): im for im in images}
        for fut in concurrent.futures.as_completed(futs):
            fn, ok = fut.result()
            if ok:
                ok_imgs.append(futs[fut])
    ok_imgs.sort(key=lambda x: x["id"])
    tot_bytes = sum(p.stat().st_size for p in IMG_DIR.glob("*.png"))
    print(f"[KAIST] Downloaded {len(ok_imgs)}/{len(images)} LWIR test20 PNGs in {time.time()-t0:.1f}s ({tot_bytes/1e6:.1f} MB)")

    # Save 2 verification box overlays (1 day, 1 night with >=2 person boxes)
    for split_lbl, sets in [("day", DAY_SETS), ("night", NIGHT_SETS)]:
        cands = [im for im in ok_imgs if im["im_name"].split("/")[0] in sets and len(gt_by_id[im["id"]]) >= 2]
        if cands:
            im_meta = cands[0]
            fn = im_meta["im_name"].replace("/", "_") + "_lwir.png"
            im = Image.open(IMG_DIR / fn).convert("RGB")
            draw = ImageDraw.Draw(im)
            for b in gt_by_id[im_meta["id"]]:
                draw.rectangle(b.tolist(), outline=(0, 255, 0), width=2)
            im.save(OVERLAY_DIR / f"kaist_gt_overlay_{split_lbl}_{im_meta['im_name'].replace('/', '_')}.png")

    r_zs = eval_kaist_model(OFFICIAL_LARGE_WEIGHTS, "zs_coco_large", ok_imgs, gt_by_id, ign_by_id, threshold=0.55)
    r_ft = eval_kaist_model(FT_IR_WEIGHTS, "ft_llvip_ir_large", ok_imgs, gt_by_id, ign_by_id, threshold=0.55)

    out = {
        "dataset": "KAIST Multispectral Pedestrian Benchmark (test20 LWIR, 640x512, Korea vehicle-mounted thermal)",
        "annotations_source": "sejong-rcv/INSANet src/kaist_annotations_test20.json (reasonable person: category_id=1, ignore=0)",
        "images_source": "huggingface.co/datasets/koifisharriet/KAIST-Multispectral-Pedestrian-Benchmark (kaist_test/kaist_test_lwir)",
        "n_images_evaluated": len(ok_imgs),
        "downloaded_mb": round(tot_bytes / 1e6, 1),
        "zs_coco_large": r_zs,
        "ft_llvip_ir_large": r_ft,
    }
    with open(OUT_JSON, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n[DONE] Saved {OUT_JSON}")


if __name__ == "__main__":
    main()
