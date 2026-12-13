#!/usr/bin/env python3
"""
Frozen Detection Evaluator for Last Seen (P2: LLVIP detection by light & size).
Loads an RF-DETR Large (704x704) checkpoint (or Medium 576 fallback), runs whole-image
or 2x2 tiled inference on LLVIP train_val or test split, evaluates person recall at IoU 0.5
per GT box height bin with image-level bootstrap 95% CIs, FP/image, and unseen-subset metrics.

Training code must NEVER import or touch LLVIP test. Threshold selection (--sweep-thresholds)
is strictly forbidden on test (enforced by assertion).
"""
import argparse
import csv
import hashlib
import json
import os
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torchvision.ops import nms

torch.cuda.set_per_process_memory_fraction(7.5 / 46.0)

from rfdetr import RFDETRLarge, RFDETRMedium

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

LLVIP_DIR = WORK_DIR / "detect/data/LLVIP"
SPLITS_PATH = Path("results/detect/llvip_splits.json")
RESULTS_DIR = WORK_DIR / "detect/work/results"
OFFICIAL_LARGE_WEIGHTS = str(WORK_DIR / "detect/weights/rf-detr-large-2026.pth")
OFFICIAL_MEDIUM_WEIGHTS = str(WORK_DIR / "detect/weights/rf-detr-medium.pth")

PERSON_CLASS_ID = 1  # COCO 1-indexed person class in RF-DETR
HEIGHT_BINS = [
    (0, 32, "<32"),
    (32, 48, "32-48"),
    (48, 64, "48-64"),
    (64, 96, "64-96"),
    (96, 128, "96-128"),
    (128, 10000, ">128"),
]
TILES_2X2_1280X1024 = [
    (0, 0, 768, 614),
    (512, 0, 1280, 614),
    (0, 410, 768, 1024),
    (512, 410, 1280, 1024),
]
TINY_N_THRESHOLD = 20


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


def parse_voc_person_boxes(xml_path: Path) -> list[list[float]]:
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
    return boxes


def apply_brightening(rgb_np: np.ndarray, mode: str) -> np.ndarray:
    if mode == "none":
        return rgb_np
    elif mode == "gamma05":
        f = rgb_np.astype(np.float32) / 255.0
        out = np.clip((f ** 0.5) * 255.0, 0.0, 255.0).astype(np.uint8)
        return out
    elif mode == "clahe":
        lab = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2LAB)
        l, a, b = cv2.split(lab)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        l2 = clahe.apply(l)
        out = cv2.cvtColor(cv2.merge([l2, a, b]), cv2.COLOR_LAB2RGB)
        return out
    else:
        raise ValueError(f"Unknown brightening mode: {mode}")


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


def match_predictions(gt_boxes: np.ndarray, pred_boxes: np.ndarray, pred_scores: np.ndarray, iou_thresh: float = 0.5):
    n_gt = len(gt_boxes)
    matched = np.zeros(n_gt, dtype=np.int32)
    matched_score = np.zeros(n_gt, dtype=np.float32)
    matched_iou = np.zeros(n_gt, dtype=np.float32)
    if len(pred_boxes) == 0:
        return matched, matched_score, matched_iou, 0
    order = np.argsort(-pred_scores)
    pred_boxes = pred_boxes[order]
    pred_scores = pred_scores[order]
    if n_gt == 0:
        return matched, matched_score, matched_iou, len(pred_boxes)
    iou_mat = compute_iou_matrix(pred_boxes, gt_boxes)
    used_gt = np.zeros(n_gt, dtype=bool)
    n_fp = 0
    for pi in range(len(pred_boxes)):
        ious = iou_mat[pi].copy()
        ious[used_gt] = -1.0
        best_gi = int(np.argmax(ious))
        best_iou = float(ious[best_gi])
        if best_iou >= iou_thresh:
            used_gt[best_gi] = True
            matched[best_gi] = 1
            matched_score[best_gi] = float(pred_scores[pi])
            matched_iou[best_gi] = best_iou
        else:
            n_fp += 1
    return matched, matched_score, matched_iou, n_fp


def bootstrap_metrics(per_image_records: list[dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """Bootstrap 95% CIs by resampling IMAGES (preserving intra-image correlation)."""
    rng = np.random.default_rng(seed)
    n_imgs = len(per_image_records)
    bin_names = [name for _, _, name in HEIGHT_BINS] + ["small_<64", "mid_64_128", "overall"]

    # Build per-image arrays: shape (n_imgs, n_bins) for gt counts and tp counts
    n_bins = len(bin_names)
    img_gt = np.zeros((n_imgs, n_bins), dtype=np.int32)
    img_tp = np.zeros((n_imgs, n_bins), dtype=np.int32)
    img_fp = np.zeros(n_imgs, dtype=np.int32)

    bin_to_idx = {b: i for i, b in enumerate(bin_names)}
    for ii, rec in enumerate(per_image_records):
        img_fp[ii] = rec["n_fp"]
        for b_info in rec["boxes"]:
            bi = bin_to_idx[b_info["height_bin"]]
            img_gt[ii, bi] += 1
            img_tp[ii, bi] += b_info["matched"]
            h = b_info["height_px"]
            if h < 64.0:
                img_gt[ii, bin_to_idx["small_<64"]] += 1
                img_tp[ii, bin_to_idx["small_<64"]] += b_info["matched"]
            elif h < 128.0:
                img_gt[ii, bin_to_idx["mid_64_128"]] += 1
                img_tp[ii, bin_to_idx["mid_64_128"]] += b_info["matched"]
            img_gt[ii, bin_to_idx["overall"]] += 1
            img_tp[ii, bin_to_idx["overall"]] += b_info["matched"]

    tot_gt = img_gt.sum(axis=0)
    tot_tp = img_tp.sum(axis=0)
    fp_per_img = float(img_fp.sum()) / max(1, n_imgs)

    # Vectorized bootstrap in chunks to keep memory small
    boot_recalls = np.full((n_boot, n_bins), np.nan, dtype=np.float64)
    boot_fp = np.zeros(n_boot, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, n_imgs, size=(sz, n_imgs))
        b_gt = img_gt[idx].sum(axis=1)
        b_tp = img_tp[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_recalls[start:start + sz] = np.where(b_gt > 0, b_tp / b_gt, np.nan)
        boot_fp[start:start + sz] = img_fp[idx].sum(axis=1) / max(1, n_imgs)

    bins_out = {}
    for bi, bname in enumerate(bin_names):
        n_g = int(tot_gt[bi])
        n_t = int(tot_tp[bi])
        rec_val = float(n_t / n_g) if n_g > 0 else None
        valid = boot_recalls[:, bi]
        valid = valid[~np.isnan(valid)]
        if len(valid) > 0 and n_g > 0:
            lo, hi = np.percentile(valid, [2.5, 97.5])
            ci = [round(float(lo), 4), round(float(hi), 4)]
        else:
            ci = [None, None]
        bins_out[bname] = {
            "n_boxes": n_g,
            "n_matched": n_t,
            "recall": round(rec_val, 4) if rec_val is not None else None,
            "ci95": ci,
            "tiny_n_flag": bool(n_g < TINY_N_THRESHOLD),
        }

    fp_lo, fp_hi = np.percentile(boot_fp, [2.5, 97.5])
    return {
        "n_images": n_imgs,
        "n_gt_boxes": int(tot_gt[bin_to_idx["overall"]]),
        "n_fp_total": int(img_fp.sum()),
        "fp_per_image": round(fp_per_img, 4),
        "fp_per_image_ci95": [round(float(fp_lo), 4), round(float(fp_hi), 4)],
        "bins": bins_out,
    }


def load_detector(model_size: str, weights_path: str):
    if model_size == "large":
        base_w = OFFICIAL_LARGE_WEIGHTS
        det_cls = RFDETRLarge
    elif model_size == "medium":
        base_w = OFFICIAL_MEDIUM_WEIGHTS
        det_cls = RFDETRMedium
    else:
        raise ValueError(f"Unsupported model_size: {model_size}")

    w_sha = sha256_file(weights_path)
    model = det_cls(pretrain_weights=base_w, device="cuda")
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    res = model.model.model.load_state_dict(sd, strict=False)
    model.model.model.eval()
    load_info = {
        "weights_path": str(weights_path),
        "weights_sha256": w_sha,
        "loaded_keys": len(sd),
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "input_resolution": int(model.model_config.resolution),
        "model_size": model_size,
        "num_params": int(sum(p.numel() for p in model.model.model.parameters())),
    }
    print(f"[MODEL] size={model_size} res={load_info['input_resolution']} params={load_info['num_params']/1e6:.2f}M "
          f"weights_sha256={w_sha[:16]}... loaded={load_info['loaded_keys']} "
          f"missing={len(load_info['missing_keys'])} unexpected={len(load_info['unexpected_keys'])}")
    return model, load_info


def extract_person_dets(det_obj):
    if det_obj is None or len(det_obj) == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    mask = det_obj.class_id == PERSON_CLASS_ID
    if not np.any(mask):
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    return det_obj.xyxy[mask].astype(np.float32), det_obj.confidence[mask].astype(np.float32)


def run_inference_whole(model, pil_imgs: list[Image.Image], score_floor: float):
    res = model.predict(pil_imgs, threshold=score_floor)
    if not isinstance(res, list):
        res = [res]
    out = []
    for det in res:
        out.append(extract_person_dets(det))
    return out


def run_inference_tiled2x2(model, pil_img: Image.Image, score_floor: float, nms_iou: float = 0.5):
    w, h = pil_img.size
    assert (w, h) == (1280, 1024), f"Expected 1280x1024 image for tiled2x2, got {(w, h)}"
    tiles = [pil_img.crop(box) for box in TILES_2X2_1280X1024]
    res = model.predict(tiles, threshold=score_floor)
    if not isinstance(res, list):
        res = [res]
    all_boxes = []
    all_scores = []
    for (x0, y0, x1, y1), det in zip(TILES_2X2_1280X1024, res):
        b, s = extract_person_dets(det)
        if len(b) > 0:
            b = b.copy()
            b[:, [0, 2]] += x0
            b[:, [1, 3]] += y0
            all_boxes.append(b)
            all_scores.append(s)
    if not all_boxes:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)
    boxes = np.concatenate(all_boxes, axis=0)
    scores = np.concatenate(all_scores, axis=0)
    keep = nms(torch.from_numpy(boxes), torch.from_numpy(scores), nms_iou).numpy()
    return boxes[keep], scores[keep]


def main():
    parser = argparse.ArgumentParser(description="Frozen RF-DETR evaluator for LLVIP")
    parser.add_argument("--model-size", default="large", choices=["large", "medium"])
    parser.add_argument("--weights", required=True)
    parser.add_argument("--modality", required=True, choices=["visible", "infrared"])
    parser.add_argument("--split", required=True, choices=["train_val", "test"])
    parser.add_argument("--brightening", default="none", choices=["none", "gamma05", "clahe"])
    parser.add_argument("--mode", default="whole", choices=["whole", "tiled2x2"])
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--sweep-thresholds", action="store_true",
                        help="ONLY allowed on train_val to choose frozen threshold once.")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--max-images", type=int, default=0, help="0 = all images")
    parser.add_argument("--out-prefix", required=True, help="Output file path prefix (without extension)")
    args = parser.parse_args()

    if args.sweep_thresholds:
        assert args.split == "train_val", "INTEGRITY VIOLATION: --sweep-thresholds is forbidden on test!"

    eval_sha = sha256_file(__file__)
    print(f"[EVAL] script={__file__} sha256={eval_sha}")

    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    fnames = list(splits[args.split])
    if args.max_images > 0:
        fnames = fnames[:args.max_images]

    img_subdir = "train" if args.split == "train_val" else "test"
    img_dir = LLVIP_DIR / args.modality / img_subdir

    # Load unseen subset map if evaluating on test
    unseen_set = None
    nn_csv = RESULTS_DIR / f"leakage_nn_{args.modality}.csv"
    if args.split == "test" and nn_csv.exists():
        unseen_set = set()
        with open(nn_csv) as f:
            for row in csv.DictReader(f):
                if int(row["phash_hamming"]) > 6:
                    unseen_set.add(row["test_file"])

    torch.cuda.reset_peak_memory_stats()
    model, load_info = load_detector(args.model_size, args.weights)

    score_floor = 0.05 if args.sweep_thresholds else args.threshold
    raw_preds = {}  # fn -> (boxes, scores)
    gt_map = {}

    sum_mean_before = 0.0
    sum_mean_after = 0.0
    t_start = time.time()

    if args.mode == "whole":
        for bi in range(0, len(fnames), args.batch_size):
            batch_fns = fnames[bi:bi + args.batch_size]
            pil_batch = []
            for fn in batch_fns:
                stem = Path(fn).stem
                gt_map[fn] = np.array(parse_voc_person_boxes(LLVIP_DIR / "Annotations" / f"{stem}.xml"),
                                      dtype=np.float32).reshape(-1, 4)
                rgb = np.asarray(Image.open(img_dir / fn).convert("RGB"))
                sum_mean_before += float(rgb.mean())
                rgb_proc = apply_brightening(rgb, args.brightening)
                sum_mean_after += float(rgb_proc.mean())
                pil_batch.append(Image.fromarray(rgb_proc))
            preds = run_inference_whole(model, pil_batch, score_floor)
            for fn, p in zip(batch_fns, preds):
                raw_preds[fn] = p
            if (bi // args.batch_size) % 100 == 0:
                print(f"  processed {min(bi + len(batch_fns), len(fnames))}/{len(fnames)} ({time.time()-t_start:.1f}s)", flush=True)
    else:
        for ii, fn in enumerate(fnames):
            stem = Path(fn).stem
            gt_map[fn] = np.array(parse_voc_person_boxes(LLVIP_DIR / "Annotations" / f"{stem}.xml"),
                                  dtype=np.float32).reshape(-1, 4)
            rgb = np.asarray(Image.open(img_dir / fn).convert("RGB"))
            sum_mean_before += float(rgb.mean())
            rgb_proc = apply_brightening(rgb, args.brightening)
            sum_mean_after += float(rgb_proc.mean())
            raw_preds[fn] = run_inference_tiled2x2(model, Image.fromarray(rgb_proc), score_floor, nms_iou=0.5)
            if (ii + 1) % 250 == 0:
                print(f"  tiled processed {ii+1}/{len(fnames)} ({time.time()-t_start:.1f}s)", flush=True)

    wall_sec = time.time() - t_start
    peak_gpu_mb = torch.cuda.max_memory_allocated() / 1e6
    mean_pix_before = sum_mean_before / max(1, len(fnames))
    mean_pix_after = sum_mean_after / max(1, len(fnames))

    if args.brightening != "none":
        assert abs(mean_pix_after - mean_pix_before) > 1.0, (
            f"ALARM: brightening {args.brightening} did not change mean pixel! "
            f"before={mean_pix_before:.2f}, after={mean_pix_after:.2f}"
        )

    out_prefix = Path(args.out_prefix)
    out_prefix.parent.mkdir(parents=True, exist_ok=True)

    if args.sweep_thresholds:
        grid = [0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
        sweep = []
        for th in grid:
            recs = []
            for fn in fnames:
                gt = gt_map[fn]
                pb, ps = raw_preds[fn]
                keep = ps >= th
                m, ms, miou, nfp = match_predictions(gt, pb[keep], ps[keep], 0.5)
                b_list = []
                for gi in range(len(gt)):
                    h = float(gt[gi, 3] - gt[gi, 1])
                    b_list.append({"height_px": h, "height_bin": height_to_bin(h), "matched": int(m[gi])})
                recs.append({"image_id": fn, "n_fp": nfp, "boxes": b_list})
            tot_gt = sum(len(r["boxes"]) for r in recs)
            tot_tp = sum(sum(b["matched"] for b in r["boxes"]) for r in recs)
            tot_fp = sum(r["n_fp"] for r in recs)
            rec_all = tot_tp / max(1, tot_gt)
            prec = tot_tp / max(1, tot_tp + tot_fp)
            f1 = 2 * prec * rec_all / max(1e-9, prec + rec_all)
            row = {
                "threshold": th,
                "recall_overall": round(rec_all, 4),
                "precision": round(prec, 4),
                "f1": round(f1, 4),
                "fp_per_image": round(tot_fp / max(1, len(recs)), 4),
                "n_tp": int(tot_tp),
                "n_fp": int(tot_fp),
                "n_gt": int(tot_gt),
            }
            sweep.append(row)
            print(f"  [SWEEP] th={th:.2f} rec={row['recall_overall']:.4f} prec={row['precision']:.4f} f1={row['f1']:.4f} fp/img={row['fp_per_image']:.4f}")
        out_json = {
            "eval_script_sha256": eval_sha,
            "model": load_info,
            "modality": args.modality,
            "split": args.split,
            "brightening": args.brightening,
            "mode": args.mode,
            "n_images": len(fnames),
            "wall_time_sec": round(wall_sec, 2),
            "ms_per_image": round(wall_sec / max(1, len(fnames)) * 1000.0, 2),
            "peak_gpu_mb": round(peak_gpu_mb, 1),
            "mean_pixel_before": round(mean_pix_before, 3),
            "mean_pixel_after": round(mean_pix_after, 3),
            "sweep": sweep,
        }
        with open(f"{out_prefix}_sweep.json", "w") as f:
            json.dump(out_json, f, indent=2)
        print(f"[DONE] Saved {out_prefix}_sweep.json in {wall_sec:.1f}s (peak_gpu={peak_gpu_mb:.1f} MB)")
        return

    # Standard frozen-threshold evaluation
    per_image_records = []
    per_box_rows = []
    per_img_rows = []
    for fn in fnames:
        gt = gt_map[fn]
        pb, ps = raw_preds[fn]
        keep = ps >= args.threshold
        pb_f, ps_f = pb[keep], ps[keep]
        m, ms, miou, nfp = match_predictions(gt, pb_f, ps_f, 0.5)
        scene = fn[:2]
        b_list = []
        for gi in range(len(gt)):
            x1, y1, x2, y2 = gt[gi]
            h = float(y2 - y1)
            hb = height_to_bin(h)
            b_list.append({"height_px": h, "height_bin": hb, "matched": int(m[gi])})
            per_box_rows.append([
                fn, scene, gi,
                round(float(x1), 1), round(float(y1), 1), round(float(x2), 1), round(float(y2), 1),
                round(h, 2), hb, int(m[gi]), round(float(ms[gi]), 5), round(float(miou[gi]), 4)
            ])
        per_image_records.append({"image_id": fn, "scene": scene, "n_fp": int(nfp), "boxes": b_list})
        per_img_rows.append([fn, scene, len(gt), int(m.sum()), int(nfp), len(pb_f)])

    metrics_all = bootstrap_metrics(per_image_records, n_boot=args.n_boot, seed=42)
    metrics_unseen = None
    if unseen_set is not None:
        unseen_recs = [r for r in per_image_records if r["image_id"] in unseen_set]
        metrics_unseen = bootstrap_metrics(unseen_recs, n_boot=args.n_boot, seed=42)

    with open(f"{out_prefix}_per_box.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "scene", "box_idx", "x1", "y1", "x2", "y2", "height_px", "height_bin", "matched", "pred_score", "iou"])
        w.writerows(per_box_rows)
    with open(f"{out_prefix}_per_image.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["image_id", "scene", "n_gt", "n_tp", "n_fp", "n_pred"])
        w.writerows(per_img_rows)

    result = {
        "eval_script_path": str(__file__),
        "eval_script_sha256": eval_sha,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "model": load_info,
        "modality": args.modality,
        "split": args.split,
        "brightening": args.brightening,
        "mode": args.mode,
        "threshold": args.threshold,
        "iou_threshold": 0.5,
        "n_boot": args.n_boot,
        "wall_time_sec": round(wall_sec, 2),
        "ms_per_image": round(wall_sec / max(1, len(fnames)) * 1000.0, 2),
        "peak_gpu_mb": round(peak_gpu_mb, 1),
        "mean_pixel_before": round(mean_pix_before, 3),
        "mean_pixel_after": round(mean_pix_after, 3),
        "metrics_all": metrics_all,
        "metrics_unseen_phash_gt6": metrics_unseen,
    }
    with open(f"{out_prefix}_metrics.json", "w") as f:
        json.dump(result, f, indent=2)

    print(f"\n=== RESULT: {args.modality} | {args.split} | bright={args.brightening} | mode={args.mode} | th={args.threshold} | res={load_info['input_resolution']} ===")
    print(f"Images={metrics_all['n_images']} GT={metrics_all['n_gt_boxes']} FP/img={metrics_all['fp_per_image']} {metrics_all['fp_per_image_ci95']} | "
          f"time={wall_sec:.1f}s ({result['ms_per_image']:.1f}ms/img) | peak_gpu={peak_gpu_mb:.1f}MB | mean_pix={mean_pix_before:.2f}->{mean_pix_after:.2f}")
    for bname, bv in metrics_all["bins"].items():
        flag = " [TINY n]" if bv["tiny_n_flag"] else ""
        print(f"  {bname:>10s}: n={bv['n_boxes']:5d}  rec={str(bv['recall']):>6s}  ci95={bv['ci95']}{flag}")
    print(f"[DONE] Saved {out_prefix}_metrics.json, _per_box.csv, _per_image.csv")


if __name__ == "__main__":
    main()
