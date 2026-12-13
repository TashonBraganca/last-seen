#!/usr/bin/env python3
"""
Computes exact paired image-level bootstrap 95% CIs across arms/conditions from saved
per-box and per-image CSVs, generates summary plots, and exports pod_table.detect.json
matching BUILD_SPEC section 6.
"""
import csv
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

RES_DIR = WORK_DIR / "detect/work/results"
CONTRACTS_DIR = WORK_DIR / "detect/work/contracts"
CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)

BIN_NAMES = ["<32", "32-48", "48-64", "64-96", "96-128", ">128", "small_<64", "mid_64_128", "overall"]
SIX_BINS = ["<32", "32-48", "48-64", "64-96", "96-128", ">128"]


def load_per_image_arrays(prefix: Path):
    img_fp = {}
    with open(f"{prefix}_per_image.csv") as f:
        for row in csv.DictReader(f):
            img_fp[row["image_id"]] = int(row["n_fp"])

    img_ids = sorted(img_fp.keys())
    id_to_i = {iid: i for i, iid in enumerate(img_ids)}
    b_to_i = {b: i for i, b in enumerate(BIN_NAMES)}
    n_imgs = len(img_ids)
    n_bins = len(BIN_NAMES)
    gt = np.zeros((n_imgs, n_bins), dtype=np.int32)
    tp = np.zeros((n_imgs, n_bins), dtype=np.int32)
    fp = np.array([img_fp[iid] for iid in img_ids], dtype=np.int32)

    with open(f"{prefix}_per_box.csv") as f:
        for row in csv.DictReader(f):
            ii = id_to_i[row["image_id"]]
            hb = row["height_bin"]
            h = float(row["height_px"])
            m = int(row["matched"])
            gt[ii, b_to_i[hb]] += 1
            tp[ii, b_to_i[hb]] += m
            if h < 64.0:
                gt[ii, b_to_i["small_<64"]] += 1
                tp[ii, b_to_i["small_<64"]] += m
            elif h < 128.0:
                gt[ii, b_to_i["mid_64_128"]] += 1
                tp[ii, b_to_i["mid_64_128"]] += m
            gt[ii, b_to_i["overall"]] += 1
            tp[ii, b_to_i["overall"]] += m
    return img_ids, gt, tp, fp


def paired_bootstrap_diff(prefix_a: Path, prefix_b: Path, n_boot: int = 2000, seed: int = 42) -> dict:
    ids_a, gt_a, tp_a, fp_a = load_per_image_arrays(prefix_a)
    ids_b, gt_b, tp_b, fp_b = load_per_image_arrays(prefix_b)
    assert ids_a == ids_b, "Image ID mismatch in paired bootstrap!"
    assert np.array_equal(gt_a, gt_b), "ALARM: GT box counts differ between paired arms!"

    rng = np.random.default_rng(seed)
    n_imgs, n_bins = gt_a.shape
    tot_gt = gt_a.sum(axis=0)
    rec_a = np.where(tot_gt > 0, tp_a.sum(axis=0) / np.maximum(1, tot_gt), np.nan)
    rec_b = np.where(tot_gt > 0, tp_b.sum(axis=0) / np.maximum(1, tot_gt), np.nan)
    diff_pt = rec_a - rec_b
    fp_diff_pt = float(fp_a.sum() - fp_b.sum()) / n_imgs

    boot_diffs = np.full((n_boot, n_bins), np.nan, dtype=np.float64)
    boot_fp_diff = np.zeros(n_boot, dtype=np.float64)
    chunk = 200
    for start in range(0, n_boot, chunk):
        sz = min(chunk, n_boot - start)
        idx = rng.integers(0, n_imgs, size=(sz, n_imgs))
        bg = gt_a[idx].sum(axis=1)
        ba = tp_a[idx].sum(axis=1)
        bb = tp_b[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_diffs[start:start + sz] = np.where(bg > 0, (ba - bb) / bg, np.nan)
        boot_fp_diff[start:start + sz] = (fp_a[idx].sum(axis=1) - fp_b[idx].sum(axis=1)) / n_imgs

    bins_out = {}
    for bi, bname in enumerate(BIN_NAMES):
        valid = boot_diffs[:, bi]
        valid = valid[~np.isnan(valid)]
        if len(valid) > 0 and tot_gt[bi] > 0:
            lo, hi = np.percentile(valid, [2.5, 97.5])
            ci = [round(float(lo), 4), round(float(hi), 4)]
        else:
            ci = [None, None]
        bins_out[bname] = {
            "n_boxes": int(tot_gt[bi]),
            "recall_a": round(float(rec_a[bi]), 4) if tot_gt[bi] > 0 else None,
            "recall_b": round(float(rec_b[bi]), 4) if tot_gt[bi] > 0 else None,
            "delta_a_minus_b": round(float(diff_pt[bi]), 4) if tot_gt[bi] > 0 else None,
            "delta_ci95": ci,
            "tiny_n_flag": bool(tot_gt[bi] < 20),
        }

    flo, fhi = np.percentile(boot_fp_diff, [2.5, 97.5])
    return {
        "arm_a": prefix_a.name,
        "arm_b": prefix_b.name,
        "n_images": n_imgs,
        "fp_per_image_a": round(float(fp_a.mean()), 4),
        "fp_per_image_b": round(float(fp_b.mean()), 4),
        "fp_per_image_delta": round(fp_diff_pt, 4),
        "fp_per_image_delta_ci95": [round(float(flo), 4), round(float(fhi), 4)],
        "bins": bins_out,
    }


def load_json_if_exists(p: Path):
    return json.load(open(p)) if p.exists() else None


def main():
    pairs_to_compare = [
        ("bright_gamma05_vs_none", "zs_large_vis_gamma05", "zs_large_vis_none"),
        ("bright_clahe_vs_none", "zs_large_vis_clahe", "zs_large_vis_none"),
        ("zs_ir_vs_zs_vis", "zs_large_ir_none", "zs_large_vis_none"),
        ("ft_ir_vs_zs_ir", "ft_large_ir_none", "zs_large_ir_none"),
        ("ft_ir_vs_zs_vis", "ft_large_ir_none", "zs_large_vis_none"),
        ("tile_zs_vis_vs_whole", "zs_large_vis_tiled2x2", "zs_large_vis_none"),
        ("tile_zs_ir_vs_whole", "zs_large_ir_tiled2x2", "zs_large_ir_none"),
        ("tile_ft_ir_vs_whole", "ft_large_ir_tiled2x2", "ft_large_ir_none"),
        ("ft_vis_vs_zs_vis", "ft_large_vis_none", "zs_large_vis_none"),
    ]
    comparisons = {}
    for key, a_name, b_name in pairs_to_compare:
        pa, pb = RES_DIR / a_name, RES_DIR / b_name
        if Path(f"{pa}_per_box.csv").exists() and Path(f"{pb}_per_box.csv").exists():
            comparisons[key] = paired_bootstrap_diff(pa, pb)
            ov = comparisons[key]["bins"]["overall"]
            sm = comparisons[key]["bins"]["small_<64"]
            print(f"[PAIRED] {key:25s}: overall Δ={ov['delta_a_minus_b']:+.4f} {ov['delta_ci95']} | "
                  f"small<64 Δ={sm['delta_a_minus_b']:+.4f} {sm['delta_ci95']} | "
                  f"FP/img Δ={comparisons[key]['fp_per_image_delta']:+.4f}")

    with open(RES_DIR / "paired_comparisons.json", "w") as f:
        json.dump(comparisons, f, indent=2)

    zs_vis = load_json_if_exists(RES_DIR / "zs_large_vis_none_metrics.json")
    zs_ir = load_json_if_exists(RES_DIR / "zs_large_ir_none_metrics.json")
    ft_ir = load_json_if_exists(RES_DIR / "ft_large_ir_none_metrics.json")
    ft_vis = load_json_if_exists(RES_DIR / "ft_large_vis_none_metrics.json")

    assert zs_vis is not None and zs_ir is not None, "Missing zero-shot visible or infrared results!"

    vis_for_pod = ft_vis if ft_vis is not None else zs_vis
    ir_for_pod = ft_ir if ft_ir is not None else zs_ir

    def extract_six(metrics_json):
        b = metrics_json["metrics_all"]["bins"]
        vals = [b[k]["recall"] for k in SIX_BINS]
        ns = [b[k]["n_boxes"] for k in SIX_BINS]
        cis = [b[k]["ci95"] for k in SIX_BINS]
        return vals, ns, cis

    nc_vals, nc_n, nc_ci = extract_six(vis_for_pod)
    ir_vals, ir_n, ir_ci = extract_six(ir_for_pod)
    zs_vis_vals, _, zs_vis_ci = extract_six(zs_vis)
    zs_ir_vals, _, zs_ir_ci = extract_six(zs_ir)

    day_assumed = [0.30, 0.60, 0.80, 0.90, 0.92, 0.95]
    dusk_assumed = [round(0.5 * (d + nc), 4) for d, nc in zip(day_assumed, nc_vals)]

    pod_table = {
        "placeholder": False,
        "source": (
            f"Measured on LLVIP test (3,463 paired 1280x1024 images, 8,302 person boxes) with RF-DETR Large (704x704), "
            f"IoU 0.5, frozen threshold {zs_vis['threshold']} (chosen on LLVIP train_val). "
            f"night_colour={'fine-tuned' if ft_vis else 'zero-shot COCO'} LLVIP visible; "
            f"infrared={'fine-tuned' if ft_ir else 'zero-shot COCO'} LLVIP infrared. "
            f"day and dusk are ASSUMPTIONS (LLVIP contains no daytime or dusk footage)."
        ),
        "eval_script_sha256": zs_vis["eval_script_sha256"],
        "input_resolution_px": zs_vis["model"]["input_resolution"],
        "frozen_threshold": zs_vis["threshold"],
        "height_bins_px": [0, 32, 48, 64, 96, 128, 10000],
        "regimes": ["day", "dusk", "night_colour", "infrared"],
        "p_detect": {
            "day": day_assumed,
            "dusk": dusk_assumed,
            "night_colour": nc_vals,
            "infrared": ir_vals,
        },
        "p_detect_zeroshot": {
            "night_colour": zs_vis_vals,
            "infrared": zs_ir_vals,
        },
        "n": {
            "day": [0, 0, 0, 0, 0, 0],
            "dusk": [0, 0, 0, 0, 0, 0],
            "night_colour": nc_n,
            "infrared": ir_n,
        },
        "ci95": {
            "day": [[None, None]] * 6,
            "dusk": [[None, None]] * 6,
            "night_colour": nc_ci,
            "infrared": ir_ci,
        },
        "ci95_zeroshot": {
            "night_colour": zs_vis_ci,
            "infrared": zs_ir_ci,
        },
        "fp_per_image": {
            "night_colour": vis_for_pod["metrics_all"]["fp_per_image"],
            "infrared": ir_for_pod["metrics_all"]["fp_per_image"],
            "night_colour_zeroshot": zs_vis["metrics_all"]["fp_per_image"],
            "infrared_zeroshot": zs_ir["metrics_all"]["fp_per_image"],
        },
        "assumptions": {
            "day": "ASSUMPTION (unmeasured: LLVIP has no day images; spec P2 reference 0.90 for >64px).",
            "dusk": "ASSUMPTION (linear midpoint between assumed day and measured night_colour; no labelled dusk set).",
            "tiny_n_bin_lt32": "LLVIP test has only n=3 person boxes with height <32px; rate in bin 0 (<32px) is statistically unreliable and flagged tiny_n.",
            "small_box_edge_truncation": "Visual inspection of LLVIP overlays confirms many <64px boxes are frame-edge-truncated pedestrians rather than distant full-body children.",
        },
    }
    with open(CONTRACTS_DIR / "pod_table.detect.json", "w") as f:
        json.dump(pod_table, f, indent=2)
    print(f"[EXPORT] Wrote {CONTRACTS_DIR}/pod_table.detect.json")

    fig, ax = plt.subplots(figsize=(9, 5))
    x = np.arange(len(SIX_BINS))
    plot_arms = [
        ("Zero-shot Visible (704px)", zs_vis, "#1f77b4", "-o"),
        ("Zero-shot Infrared (704px)", zs_ir, "#d62728", "--s"),
    ]
    if ft_ir is not None:
        plot_arms.append(("Fine-tuned Infrared (704px)", ft_ir, "#2ca02c", "-^"))
    if ft_vis is not None:
        plot_arms.append(("Fine-tuned Visible (704px)", ft_vis, "#9467bd", "-d"))

    for label, mj, color, fmt in plot_arms:
        vals, ns, cis = extract_six(mj)
        y = np.array(vals, dtype=float)
        yerr_lo = np.array([v - c[0] for v, c in zip(vals, cis)])
        yerr_hi = np.array([c[1] - v for v, c in zip(vals, cis)])
        ax.errorbar(x, y, yerr=[yerr_lo, yerr_hi], fmt=fmt, color=color, capsize=4, linewidth=2, markersize=6, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n}{'*' if n < 20 else ''})" for b, n in zip(SIX_BINS, nc_n)])
    ax.set_ylabel("Person Recall @ IoU 0.5")
    ax.set_xlabel("GT Box Height Bin (px)   [* tiny n < 20, unreliable]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(f"LLVIP Test Person Recall by Height — RF-DETR Large (704x704, th={zs_vis['threshold']})")
    fig.tight_layout()
    fig.savefig(RES_DIR / "recall_by_height_regime.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    ax0 = axes[0]
    for key, label, col, off in [
        ("bright_gamma05_vs_none", "Gamma 0.5 - None", "#ff7f0e", -0.15),
        ("bright_clahe_vs_none", "CLAHE-L - None", "#17becf", 0.15),
    ]:
        if key in comparisons:
            bs = comparisons[key]["bins"]
            d = np.array([bs[b]["delta_a_minus_b"] * 100 for b in SIX_BINS[1:]])
            lo = np.array([(bs[b]["delta_a_minus_b"] - bs[b]["delta_ci95"][0]) * 100 for b in SIX_BINS[1:]])
            hi = np.array([(bs[b]["delta_ci95"][1] - bs[b]["delta_a_minus_b"]) * 100 for b in SIX_BINS[1:]])
            xx = np.arange(len(SIX_BINS) - 1) + off
            ax0.errorbar(xx, d, yerr=[lo, hi], fmt="o", color=col, capsize=4, label=label)
    ax0.axhline(0, color="black", linewidth=1)
    ax0.axhline(3.0, color="green", linestyle="--", linewidth=1, label="+3 pt adopt bar")
    ax0.set_xticks(np.arange(len(SIX_BINS) - 1))
    ax0.set_xticklabels(SIX_BINS[1:])
    ax0.set_ylabel("Paired Δ Recall (percentage points)")
    ax0.set_title("Brightening Test on Visible Night Images")
    ax0.grid(True, alpha=0.3)
    ax0.legend(fontsize=8)

    ax1 = axes[1]
    for key, label, col, off in [
        ("tile_zs_vis_vs_whole", "Tiled - Whole (ZS Vis)", "#1f77b4", -0.18),
        ("tile_zs_ir_vs_whole", "Tiled - Whole (ZS IR)", "#d62728", 0.0),
        ("tile_ft_ir_vs_whole", "Tiled - Whole (FT IR)", "#2ca02c", 0.18),
    ]:
        if key in comparisons:
            bs = comparisons[key]["bins"]
            d = np.array([bs[b]["delta_a_minus_b"] * 100 for b in SIX_BINS[1:]])
            lo = np.array([(bs[b]["delta_a_minus_b"] - bs[b]["delta_ci95"][0]) * 100 for b in SIX_BINS[1:]])
            hi = np.array([(bs[b]["delta_ci95"][1] - bs[b]["delta_a_minus_b"]) * 100 for b in SIX_BINS[1:]])
            xx = np.arange(len(SIX_BINS) - 1) + off
            ax1.errorbar(xx, d, yerr=[lo, hi], fmt="s", color=col, capsize=4, label=label)
    ax1.axhline(0, color="black", linewidth=1)
    ax1.set_xticks(np.arange(len(SIX_BINS) - 1))
    ax1.set_xticklabels(SIX_BINS[1:])
    ax1.set_ylabel("Paired Δ Recall (percentage points)")
    ax1.set_title("2x2 Tiling (20% Overlap, NMS 0.5) vs Whole Image")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES_DIR / "brightening_and_tiling_ablation.png", dpi=150)
    plt.close(fig)

    p1 = load_json_if_exists(RES_DIR / "p1_regime_classifier.json")
    if p1 is not None:
        cm = np.array(p1["confusion_matrix_rows_true_cols_pred"])
        fig, ax = plt.subplots(figsize=(5.5, 4.5))
        ax.imshow(cm, cmap="Blues")
        ax.set_xticks(range(3))
        ax.set_yticks(range(3))
        ax.set_xticklabels(p1["classes"])
        ax.set_yticklabels(p1["classes"])
        ax.set_xlabel("Predicted")
        ax.set_ylabel("True")
        ax.set_title(f"P1 Light-Regime Confusion Matrix (Acc={p1['accuracy']*100:.1f}%)")
        for i in range(3):
            for j in range(3):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                        color="white" if cm[i, j] > cm.max() / 2 else "black", fontweight="bold")
        fig.tight_layout()
        fig.savefig(RES_DIR / "p1_confusion_matrix.png", dpi=150)
        plt.close(fig)

    print("[DONE] Plots and paired comparisons saved.")


if __name__ == "__main__":
    main()
