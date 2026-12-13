#!/usr/bin/env python3
"""
Companion threshold-free evaluator (added 03:40 IST / 22:10 UTC after seeing epoch-0 IR result).
Does NOT modify or replace frozen eval_detect.py; keeps frozen th=0.55 as pre-registered primary.
For any checkpoint & modality:
  1. Runs inference on train_val (llvip_splits_v2.json) down to score=0.01 -> computes AP50
     AND selects the exact confidence threshold th_fp005 giving <= 0.05 FP/image on train_val.
  2. Runs inference on test down to score=0.01 -> computes:
       - AP50 (all-point continuous PR AUC at IoU 0.5, person class) on test (and per sequence)
       - Recall overall & per height bin at matched FA threshold th_fp005 (from train_val)
         with sequence-cluster 95% CIs (7 sequences) AND image-level 95% CIs.
"""
import argparse
import csv
import hashlib
import json
import time
import xml.etree.ElementTree as ET
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

torch.cuda.set_per_process_memory_fraction(6.5 / 46.0)

from rfdetr import RFDETRLarge

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

LLVIP_DIR = WORK_DIR / "detect/data/LLVIP"
SPLITS_PATH = Path("results/detect/llvip_splits_v2.json")
OFFICIAL_LARGE_WEIGHTS = str(WORK_DIR / "detect/weights/rf-detr-large-2026.pth")
PERSON_CLASS_ID = 1
HEIGHT_BINS = [
    (0, 32, "<32"),
    (32, 48, "32-48"),
    (48, 64, "48-64"),
    (64, 96, "64-96"),
    (96, 128, "96-128"),
    (128, 10000, ">128"),
]
BIN_NAMES = [b[2] for b in HEIGHT_BINS] + ["small_<64", "mid_64_128", "overall"]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def height_to_bin(h: float) -> str:
    for lo, hi, name in HEIGHT_BINS:
        if lo <= h < hi:
            return name
    return ">128"


def parse_voc_person_boxes(xml_path: Path) -> np.ndarray:
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        if obj.find("name").text.strip() == "person":
            bb = obj.find("bndbox")
            boxes.append([
                float(bb.find("xmin").text),
                float(bb.find("ymin").text),
                float(bb.find("xmax").text),
                float(bb.find("ymax").text),
            ])
    return np.array(boxes, dtype=np.float32).reshape(-1, 4)


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


def run_preds(model, fnames: list[str], img_dir: Path, score_floor: float = 0.01, batch_size: int = 8):
    preds = {}
    gts = {}
    t0 = time.time()
    for bi in range(0, len(fnames), batch_size):
        bfns = fnames[bi:bi + batch_size]
        pils = [Image.open(img_dir / fn).convert("RGB") for fn in bfns]
        res = model.predict(pils, threshold=score_floor)
        if not isinstance(res, list):
            res = [res]
        for fn, det in zip(bfns, res):
            gts[fn] = parse_voc_person_boxes(LLVIP_DIR / "Annotations" / f"{Path(fn).stem}.xml")
            if det is None or len(det) == 0:
                preds[fn] = (np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32))
            else:
                mask = det.class_id == PERSON_CLASS_ID
                preds[fn] = (det.xyxy[mask].astype(np.float32), det.confidence[mask].astype(np.float32))
    return gts, preds, time.time() - t0


def compute_ap50_and_fp_curve(fnames: list[str], gts: dict, preds: dict, iou_thresh: float = 0.5):
    """Exact VOC/COCO all-point AP50 across all predictions sorted globally by score."""
    all_scores = []
    all_is_tp = []
    total_gt = 0
    for fn in fnames:
        gt = gts[fn]
        total_gt += len(gt)
        pb, ps = preds[fn]
        if len(pb) == 0:
            continue
        order = np.argsort(-ps)
        pb = pb[order]
        ps = ps[order]
        if len(gt) == 0:
            all_scores.append(ps)
            all_is_tp.append(np.zeros(len(ps), dtype=np.int32))
            continue
        iou_m = compute_iou_matrix(pb, gt)
        used = np.zeros(len(gt), dtype=bool)
        tp_arr = np.zeros(len(ps), dtype=np.int32)
        for pi in range(len(pb)):
            ious = iou_m[pi].copy()
            ious[used] = -1.0
            gi = int(np.argmax(ious))
            if ious[gi] >= iou_thresh:
                used[gi] = True
                tp_arr[pi] = 1
        all_scores.append(ps)
        all_is_tp.append(tp_arr)

    if not all_scores:
        return 0.0, 0.99, {"n_gt": total_gt, "n_images": len(fnames)}

    scores = np.concatenate(all_scores)
    is_tp = np.concatenate(all_is_tp)
    order = np.argsort(-scores, kind="mergesort")
    scores = scores[order]
    is_tp = is_tp[order]
    is_fp = 1 - is_tp

    cum_tp = np.cumsum(is_tp)
    cum_fp = np.cumsum(is_fp)
    rec = cum_tp / max(1, total_gt)
    prec = cum_tp / np.maximum(1, cum_tp + cum_fp)

    # All-point interpolated AP50 (standard VOC2010+/COCO AP@0.5)
    mrec = np.concatenate(([0.0], rec, [1.0]))
    mpre = np.concatenate(([1.0], prec, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    ap50 = float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))

    # Find lowest threshold achieving <= 0.05 FP/image on this split
    n_imgs = len(fnames)
    max_fp = 0.05 * n_imgs
    ok = np.where(cum_fp <= max_fp)[0]
    if len(ok) > 0:
        last_ok = int(ok[-1])
        th_fp005 = float(scores[last_ok])
        rec_at_005 = float(rec[last_ok])
        fp_at_005 = float(cum_fp[last_ok] / n_imgs)
    else:
        th_fp005 = float(scores[0] + 1e-4)
        rec_at_005 = 0.0
        fp_at_005 = 0.0

    return round(ap50, 4), round(th_fp005, 5), {
        "n_images": n_imgs,
        "n_gt": total_gt,
        "ap50": round(ap50, 4),
        "th_at_005_fp_per_img": round(th_fp005, 5),
        "recall_at_005_fp_per_img": round(rec_at_005, 4),
        "actual_fp_per_img": round(fp_at_005, 4),
    }


def eval_at_threshold_with_cis(fnames: list[str], gts: dict, preds: dict, threshold: float, n_boot_seq: int = 5000, n_boot_img: int = 2000):
    b_to_i = {b: i for i, b in enumerate(BIN_NAMES)}
    n_imgs = len(fnames)
    n_bins = len(BIN_NAMES)
    img_gt = np.zeros((n_imgs, n_bins), dtype=np.int32)
    img_tp = np.zeros((n_imgs, n_bins), dtype=np.int32)
    img_fp = np.zeros(n_imgs, dtype=np.int32)
    seqs = [fn[:2] for fn in fnames]

    for ii, fn in enumerate(fnames):
        gt = gts[fn]
        pb, ps = preds[fn]
        keep = ps >= threshold
        pb, ps = pb[keep], ps[keep]
        order = np.argsort(-ps)
        pb = pb[order]
        matched = np.zeros(len(gt), dtype=np.int32)
        nfp = 0
        if len(pb) > 0:
            if len(gt) == 0:
                nfp = len(pb)
            else:
                iou_m = compute_iou_matrix(pb, gt)
                used = np.zeros(len(gt), dtype=bool)
                for pi in range(len(pb)):
                    ious = iou_m[pi].copy()
                    ious[used] = -1.0
                    gi = int(np.argmax(ious))
                    if ious[gi] >= 0.5:
                        used[gi] = True
                        matched[gi] = 1
                    else:
                        nfp += 1
        img_fp[ii] = nfp
        for gi in range(len(gt)):
            h = float(gt[gi, 3] - gt[gi, 1])
            hb = height_to_bin(h)
            img_gt[ii, b_to_i[hb]] += 1
            img_tp[ii, b_to_i[hb]] += matched[gi]
            if h < 64.0:
                img_gt[ii, b_to_i["small_<64"]] += 1
                img_tp[ii, b_to_i["small_<64"]] += matched[gi]
            elif h < 128.0:
                img_gt[ii, b_to_i["mid_64_128"]] += 1
                img_tp[ii, b_to_i["mid_64_128"]] += matched[gi]
            img_gt[ii, b_to_i["overall"]] += 1
            img_tp[ii, b_to_i["overall"]] += matched[gi]

    # Sequence aggregation
    seq_names = sorted(set(seqs))
    s_to_i = {s: i for i, s in enumerate(seq_names)}
    n_s = len(seq_names)
    seq_gt = np.zeros((n_s, n_bins), dtype=np.int32)
    seq_tp = np.zeros((n_s, n_bins), dtype=np.int32)
    seq_fp = np.zeros(n_s, dtype=np.int32)
    seq_ni = np.zeros(n_s, dtype=np.int32)
    for ii, sc in enumerate(seqs):
        si = s_to_i[sc]
        seq_gt[si] += img_gt[ii]
        seq_tp[si] += img_tp[ii]
        seq_fp[si] += img_fp[ii]
        seq_ni[si] += 1

    rng = np.random.default_rng(42)
    sidx = rng.integers(0, n_s, size=(n_boot_seq, n_s))
    s_bg = seq_gt[sidx].sum(axis=1)
    s_bt = seq_tp[sidx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        s_brec = np.where(s_bg > 0, s_bt / s_bg, np.nan)
    s_bfpi = seq_fp[sidx].sum(axis=1) / np.maximum(1, seq_ni[sidx].sum(axis=1))

    # Image-level bootstrap
    i_brec = np.full((n_boot_img, n_bins), np.nan)
    for st in range(0, n_boot_img, 200):
        sz = min(200, n_boot_img - st)
        iidx = rng.integers(0, n_imgs, size=(sz, n_imgs))
        ibg = img_gt[iidx].sum(axis=1)
        ibt = img_tp[iidx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            i_brec[st:st + sz] = np.where(ibg > 0, ibt / ibg, np.nan)

    tot_gt = img_gt.sum(axis=0)
    tot_tp = img_tp.sum(axis=0)
    bins_out = {}
    for bi, bname in enumerate(BIN_NAMES):
        vs = s_brec[:, bi][~np.isnan(s_brec[:, bi])]
        vi = i_brec[:, bi][~np.isnan(i_brec[:, bi])]
        bins_out[bname] = {
            "n_boxes": int(tot_gt[bi]),
            "n_matched": int(tot_tp[bi]),
            "recall": round(float(tot_tp[bi] / tot_gt[bi]), 4) if tot_gt[bi] > 0 else None,
            "ci95_seq_cluster": [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if len(vs) > 0 and tot_gt[bi] > 0 else [None, None],
            "ci95_image": [round(float(x), 4) for x in np.percentile(vi, [2.5, 97.5])] if len(vi) > 0 and tot_gt[bi] > 0 else [None, None],
            "tiny_n_flag": bool(tot_gt[bi] < 20),
        }

    # Per-sequence AP50 & matched-FA recall
    per_seq = {}
    ov_i = BIN_NAMES.index("overall")
    for si, sc in enumerate(seq_names):
        sfns = [fn for fn in fnames if fn[:2] == sc]
        ap_sc, _, _ = compute_ap50_and_fp_curve(sfns, gts, preds)
        per_seq[sc] = {
            "n_images": int(seq_ni[si]),
            "n_gt": int(seq_gt[si, ov_i]),
            "ap50": ap_sc,
            "recall_at_matched_fa": round(float(seq_tp[si, ov_i] / max(1, seq_gt[si, ov_i])), 4),
            "fp_per_image": round(float(seq_fp[si] / max(1, seq_ni[si])), 4),
        }

    return {
        "threshold_used": threshold,
        "fp_per_image": round(float(img_fp.sum() / max(1, n_imgs)), 4),
        "fp_per_image_ci95_seq_cluster": [round(float(x), 4) for x in np.percentile(s_bfpi, [2.5, 97.5])],
        "bins": bins_out,
        "per_sequence": per_seq,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", required=True)
    p.add_argument("--modality", required=True, choices=["visible", "infrared"])
    p.add_argument("--tag", required=True)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--out-json", required=True)
    args = p.parse_args()

    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    val_fns = list(splits["train_val"])
    test_fns = list(splits["test"])

    torch.cuda.reset_peak_memory_stats()
    w_sha = sha256_file(args.weights)
    rf = RFDETRLarge(pretrain_weights=OFFICIAL_LARGE_WEIGHTS, device="cuda")
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    rf.model.model.load_state_dict(sd, strict=False)
    rf.model.model.eval()

    val_gts, val_preds, dt_val = run_preds(rf, val_fns, LLVIP_DIR / args.modality / "train", 0.01, args.batch_size)
    val_ap50, th_005, val_summary = compute_ap50_and_fp_curve(val_fns, val_gts, val_preds)
    val_at_005 = eval_at_threshold_with_cis(val_fns, val_gts, val_preds, th_005)
    print(f"[{args.tag}] VAL ({args.modality}, {dt_val:.1f}s): AP50={val_ap50:.4f} | th@0.05FP/img={th_005:.4f} -> val_rec={val_summary['recall_at_005_fp_per_img']:.4f} (fp/img={val_summary['actual_fp_per_img']:.4f})", flush=True)

    te_gts, te_preds, dt_te = run_preds(rf, test_fns, LLVIP_DIR / args.modality / "test", 0.01, args.batch_size)
    te_ap50, te_th_oracle_unused, te_summary = compute_ap50_and_fp_curve(test_fns, te_gts, te_preds)
    te_at_val005 = eval_at_threshold_with_cis(test_fns, te_gts, te_preds, th_005)

    # Sequence-cluster bootstrap on test AP50 (resample the 7 sequences' AP50 — or pooled per-sequence PR)
    seq_names = sorted(set(fn[:2] for fn in test_fns))
    seq_aps = [te_at_val005["per_sequence"][sc]["ap50"] for sc in seq_names]
    rng = np.random.default_rng(42)
    b_aps = np.mean(rng.choice(seq_aps, size=(5000, len(seq_aps)), replace=True), axis=1)
    ap50_seq_ci = [round(float(x), 4) for x in np.percentile(b_aps, [2.5, 97.5])]

    pk_mb = round(torch.cuda.max_memory_allocated() / 1e6, 1)
    out = {
        "note": "Added at 03:40 IST (22:10 UTC) after seeing epoch-0 IR result; companion to pre-registered frozen th=0.55.",
        "tag": args.tag,
        "modality": args.modality,
        "weights_path": args.weights,
        "weights_sha256": w_sha,
        "input_resolution": int(rf.model_config.resolution),
        "peak_gpu_mb": pk_mb,
        "train_val": {
            "wall_sec": round(dt_val, 1),
            "summary": val_summary,
            "at_val_005_fp_per_img": val_at_005,
        },
        "test": {
            "wall_sec": round(dt_te, 1),
            "ap50_overall": te_ap50,
            "ap50_mean_across_7_seqs": round(float(np.mean(seq_aps)), 4),
            "ap50_seq_bootstrap_ci95": ap50_seq_ci,
            "at_val_005_fp_per_img": te_at_val005,
        },
    }
    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(out, f, indent=2)

    ov = te_at_val005["bins"]["overall"]
    sm = te_at_val005["bins"]["small_<64"]
    md = te_at_val005["bins"]["mid_64_128"]
    lg = te_at_val005["bins"][">128"]
    print(f"[{args.tag}] TEST ({args.modality}, {dt_te:.1f}s, peak={pk_mb}MB): AP50={te_ap50:.4f} (seq-mean={out['test']['ap50_mean_across_7_seqs']:.4f} {ap50_seq_ci})")
    print(f"  @val_th={th_005:.4f} (test FP/img={te_at_val005['fp_per_image']:.4f} {te_at_val005['fp_per_image_ci95_seq_cluster']}):")
    print(f"    overall={ov['recall']} {ov['ci95_seq_cluster']} | small<64={sm['recall']} {sm['ci95_seq_cluster']} | mid={md['recall']} {md['ci95_seq_cluster']} | >128={lg['recall']} {lg['ci95_seq_cluster']}")


if __name__ == "__main__":
    main()
