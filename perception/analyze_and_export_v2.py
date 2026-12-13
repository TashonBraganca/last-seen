#!/usr/bin/env python3
"""
Computes:
  1. Sequence-level cluster bootstrap 95% CIs (resampling the 7 LLVIP test sequences
     19..24, 26 with replacement, N=5000) AND image-level bootstrap 95% CIs (labelled).
  2. Per-sequence recall breakdown across all 7 test sequences.
  3. Same-camera Day (lum>=90, n=215) vs Dusk/Mid (45<=lum<90, n=105) vs Night (lum<45, n=213)
     analysis on test sequence 26 for both visible and infrared.
  4. Paired cluster & image bootstrap diffs for brightening, tiling, and fine-tuning.
  5. Summary plots and contracts/pod_table.detect.json (BUILD_SPEC section 6).
"""
import csv
import json
from collections import defaultdict
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

LLVIP_DIR = WORK_DIR / "detect/data/LLVIP"
RES_DIR = WORK_DIR / "detect/work/results"
CONTRACTS_DIR = WORK_DIR / "detect/work/contracts"
CONTRACTS_DIR.mkdir(parents=True, exist_ok=True)

BIN_NAMES = ["<32", "32-48", "48-64", "64-96", "96-128", ">128", "small_<64", "mid_64_128", "overall"]
SIX_BINS = ["<32", "32-48", "48-64", "64-96", "96-128", ">128"]
TEST_SEQS = ["19", "20", "21", "22", "23", "24", "26"]


def load_per_image_and_seq_arrays(prefix: Path):
    img_fp = {}
    img_seq = {}
    with open(f"{prefix}_per_image.csv") as f:
        for row in csv.DictReader(f):
            iid = row["image_id"]
            img_fp[iid] = int(row["n_fp"])
            img_seq[iid] = row["scene"]

    img_ids = sorted(img_fp.keys())
    id_to_i = {iid: i for i, iid in enumerate(img_ids)}
    b_to_i = {b: i for i, b in enumerate(BIN_NAMES)}
    n_imgs = len(img_ids)
    n_bins = len(BIN_NAMES)
    gt = np.zeros((n_imgs, n_bins), dtype=np.int32)
    tp = np.zeros((n_imgs, n_bins), dtype=np.int32)
    fp = np.array([img_fp[iid] for iid in img_ids], dtype=np.int32)
    seqs = [img_seq[iid] for iid in img_ids]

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

    # Aggregate by sequence (7 clusters)
    seq_names = sorted(set(seqs))
    s_to_i = {s: i for i, s in enumerate(seq_names)}
    n_s = len(seq_names)
    seq_gt = np.zeros((n_s, n_bins), dtype=np.int32)
    seq_tp = np.zeros((n_s, n_bins), dtype=np.int32)
    seq_fp = np.zeros(n_s, dtype=np.int32)
    seq_nimg = np.zeros(n_s, dtype=np.int32)
    for ii, sc in enumerate(seqs):
        si = s_to_i[sc]
        seq_gt[si] += gt[ii]
        seq_tp[si] += tp[ii]
        seq_fp[si] += fp[ii]
        seq_nimg[si] += 1

    return img_ids, seqs, gt, tp, fp, seq_names, seq_gt, seq_tp, seq_fp, seq_nimg


def cluster_bootstrap_single(prefix: Path, n_boot: int = 5000, seed: int = 42) -> dict:
    img_ids, seqs, gt, tp, fp, seq_names, seq_gt, seq_tp, seq_fp, seq_nimg = load_per_image_and_seq_arrays(prefix)
    rng = np.random.default_rng(seed)
    n_s, n_bins = seq_gt.shape
    tot_gt = seq_gt.sum(axis=0)
    tot_tp = seq_tp.sum(axis=0)

    idx = rng.integers(0, n_s, size=(n_boot, n_s))
    b_gt = seq_gt[idx].sum(axis=1)
    b_tp = seq_tp[idx].sum(axis=1)
    b_fp = seq_fp[idx].sum(axis=1)
    b_ni = seq_nimg[idx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        b_rec = np.where(b_gt > 0, b_tp / b_gt, np.nan)
    b_fpi = b_fp / np.maximum(1, b_ni)

    bins_out = {}
    for bi, bname in enumerate(BIN_NAMES):
        valid = b_rec[:, bi]
        valid = valid[~np.isnan(valid)]
        ci = [round(float(x), 4) for x in np.percentile(valid, [2.5, 97.5])] if len(valid) > 0 and tot_gt[bi] > 0 else [None, None]
        bins_out[bname] = {
            "n_boxes": int(tot_gt[bi]),
            "n_matched": int(tot_tp[bi]),
            "recall": round(float(tot_tp[bi] / tot_gt[bi]), 4) if tot_gt[bi] > 0 else None,
            "ci95_seq_cluster": ci,
            "tiny_n_flag": bool(tot_gt[bi] < 20),
        }

    # Per-sequence breakdown
    per_seq = {}
    ov_i = BIN_NAMES.index("overall")
    sm_i = BIN_NAMES.index("small_<64")
    md_i = BIN_NAMES.index("mid_64_128")
    lg_i = BIN_NAMES.index(">128")
    for si, sc in enumerate(seq_names):
        per_seq[sc] = {
            "n_images": int(seq_nimg[si]),
            "n_gt_overall": int(seq_gt[si, ov_i]),
            "recall_overall": round(float(seq_tp[si, ov_i] / max(1, seq_gt[si, ov_i])), 4),
            "n_gt_small_lt64": int(seq_gt[si, sm_i]),
            "recall_small_lt64": round(float(seq_tp[si, sm_i] / seq_gt[si, sm_i]), 4) if seq_gt[si, sm_i] > 0 else None,
            "n_gt_mid_64_128": int(seq_gt[si, md_i]),
            "recall_mid_64_128": round(float(seq_tp[si, md_i] / seq_gt[si, md_i]), 4) if seq_gt[si, md_i] > 0 else None,
            "n_gt_gt128": int(seq_gt[si, lg_i]),
            "recall_gt128": round(float(seq_tp[si, lg_i] / max(1, seq_gt[si, lg_i])), 4),
            "fp_per_image": round(float(seq_fp[si] / max(1, seq_nimg[si])), 4),
        }

    fplo, fphi = np.percentile(b_fpi, [2.5, 97.5])
    return {
        "arm": prefix.name,
        "n_sequences": n_s,
        "sequences": seq_names,
        "fp_per_image": round(float(seq_fp.sum() / max(1, seq_nimg.sum())), 4),
        "fp_per_image_ci95_seq_cluster": [round(float(fplo), 4), round(float(fphi), 4)],
        "bins": bins_out,
        "per_sequence": per_seq,
    }


def paired_bootstrap_both(prefix_a: Path, prefix_b: Path, n_boot_img: int = 2000, n_boot_seq: int = 5000, seed: int = 42) -> dict:
    ids_a, _, gt_a, tp_a, fp_a, seqs_a, sgt_a, stp_a, sfp_a, sni_a = load_per_image_and_seq_arrays(prefix_a)
    ids_b, _, gt_b, tp_b, fp_b, seqs_b, sgt_b, stp_b, sfp_b, sni_b = load_per_image_and_seq_arrays(prefix_b)
    assert ids_a == ids_b and seqs_a == seqs_b
    assert np.array_equal(gt_a, gt_b), "ALARM: GT box counts differ between paired arms!"

    rng = np.random.default_rng(seed)
    n_imgs, n_bins = gt_a.shape
    n_s = len(seqs_a)
    tot_gt = gt_a.sum(axis=0)
    rec_a = np.where(tot_gt > 0, tp_a.sum(axis=0) / np.maximum(1, tot_gt), np.nan)
    rec_b = np.where(tot_gt > 0, tp_b.sum(axis=0) / np.maximum(1, tot_gt), np.nan)
    diff_pt = rec_a - rec_b
    fp_diff_pt = float(fp_a.sum() - fp_b.sum()) / n_imgs

    # Image-level paired bootstrap
    boot_img = np.full((n_boot_img, n_bins), np.nan, dtype=np.float64)
    boot_fp_img = np.zeros(n_boot_img, dtype=np.float64)
    for start in range(0, n_boot_img, 200):
        sz = min(200, n_boot_img - start)
        idx = rng.integers(0, n_imgs, size=(sz, n_imgs))
        bg = gt_a[idx].sum(axis=1)
        ba = tp_a[idx].sum(axis=1)
        bb = tp_b[idx].sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            boot_img[start:start + sz] = np.where(bg > 0, (ba - bb) / bg, np.nan)
        boot_fp_img[start:start + sz] = (fp_a[idx].sum(axis=1) - fp_b[idx].sum(axis=1)) / n_imgs

    # Sequence-level cluster paired bootstrap (7 sequences)
    sidx = rng.integers(0, n_s, size=(n_boot_seq, n_s))
    sbg = sgt_a[sidx].sum(axis=1)
    sba = stp_a[sidx].sum(axis=1)
    sbb = stp_b[sidx].sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        boot_seq = np.where(sbg > 0, (sba - sbb) / sbg, np.nan)
    boot_fp_seq = (sfp_a[sidx].sum(axis=1) - sfp_b[sidx].sum(axis=1)) / np.maximum(1, sni_a[sidx].sum(axis=1))

    bins_out = {}
    for bi, bname in enumerate(BIN_NAMES):
        vi = boot_img[:, bi][~np.isnan(boot_img[:, bi])]
        vs = boot_seq[:, bi][~np.isnan(boot_seq[:, bi])]
        ci_i = [round(float(x), 4) for x in np.percentile(vi, [2.5, 97.5])] if len(vi) > 0 and tot_gt[bi] > 0 else [None, None]
        ci_s = [round(float(x), 4) for x in np.percentile(vs, [2.5, 97.5])] if len(vs) > 0 and tot_gt[bi] > 0 else [None, None]
        bins_out[bname] = {
            "n_boxes": int(tot_gt[bi]),
            "recall_a": round(float(rec_a[bi]), 4) if tot_gt[bi] > 0 else None,
            "recall_b": round(float(rec_b[bi]), 4) if tot_gt[bi] > 0 else None,
            "delta_a_minus_b": round(float(diff_pt[bi]), 4) if tot_gt[bi] > 0 else None,
            "delta_ci95_seq_cluster": ci_s,
            "delta_ci95_image": ci_i,
            "tiny_n_flag": bool(tot_gt[bi] < 20),
        }

    return {
        "arm_a": prefix_a.name,
        "arm_b": prefix_b.name,
        "n_images": n_imgs,
        "n_sequences": n_s,
        "fp_per_image_a": round(float(fp_a.mean()), 4),
        "fp_per_image_b": round(float(fp_b.mean()), 4),
        "fp_per_image_delta": round(fp_diff_pt, 4),
        "fp_per_image_delta_ci95_seq_cluster": [round(float(x), 4) for x in np.percentile(boot_fp_seq, [2.5, 97.5])],
        "fp_per_image_delta_ci95_image": [round(float(x), 4) for x in np.percentile(boot_fp_img, [2.5, 97.5])],
        "bins": bins_out,
    }


def analyze_seq26_day_vs_night(arm_names: list[str]) -> dict:
    """Compute same-camera Day (lum>=90) vs Dusk/Mid (45<=lum<90) vs Night (lum<45) recall on seq 26."""
    lum_map = {}
    for p in sorted((LLVIP_DIR / "visible/test").glob("26*.jpg")):
        lum_map[p.name] = float(np.asarray(Image.open(p).convert("L"), dtype=np.float32).mean())

    def bucket(lum):
        if lum >= 90.0:
            return "day_lum_ge90"
        elif lum >= 45.0:
            return "dusk_mid_45_90"
        else:
            return "night_lum_lt45"

    img_bucket = {fn: bucket(v) for fn, v in lum_map.items()}
    bucket_counts = {b: sum(1 for v in img_bucket.values() if v == b) for b in ["day_lum_ge90", "dusk_mid_45_90", "night_lum_lt45"]}

    out = {"seq": "26", "image_counts": bucket_counts, "arms": {}}
    for arm in arm_names:
        pbox = RES_DIR / f"{arm}_per_box.csv"
        pimg = RES_DIR / f"{arm}_per_image.csv"
        if not pbox.exists():
            continue
        b_stats = {b: {"n_images": 0, "n_gt": 0, "n_tp": 0, "n_fp": 0, "n_gt_gt128": 0, "n_tp_gt128": 0, "n_gt_le128": 0, "n_tp_le128": 0}
                   for b in ["day_lum_ge90", "dusk_mid_45_90", "night_lum_lt45"]}
        with open(pimg) as f:
            for row in csv.DictReader(f):
                if row["scene"] == "26":
                    bk = img_bucket[row["image_id"]]
                    b_stats[bk]["n_images"] += 1
                    b_stats[bk]["n_fp"] += int(row["n_fp"])
        with open(pbox) as f:
            for row in csv.DictReader(f):
                if row["scene"] == "26":
                    bk = img_bucket[row["image_id"]]
                    m = int(row["matched"])
                    h = float(row["height_px"])
                    b_stats[bk]["n_gt"] += 1
                    b_stats[bk]["n_tp"] += m
                    if h >= 128.0:
                        b_stats[bk]["n_gt_gt128"] += 1
                        b_stats[bk]["n_tp_gt128"] += m
                    else:
                        b_stats[bk]["n_gt_le128"] += 1
                        b_stats[bk]["n_tp_le128"] += m
        for bk, st in b_stats.items():
            st["recall_overall"] = round(st["n_tp"] / max(1, st["n_gt"]), 4)
            st["recall_gt128"] = round(st["n_tp_gt128"] / max(1, st["n_gt_gt128"]), 4) if st["n_gt_gt128"] > 0 else None
            st["recall_le128"] = round(st["n_tp_le128"] / max(1, st["n_gt_le128"]), 4) if st["n_gt_le128"] > 0 else None
            st["fp_per_image"] = round(st["n_fp"] / max(1, st["n_images"]), 4)
        out["arms"][arm] = b_stats
    return out


def load_json_if_exists(p: Path):
    return json.load(open(p)) if p.exists() else None


def main():
    all_arms = [
        "zs_large_vis_none", "zs_large_ir_none",
        "zs_large_vis_gamma05", "zs_large_vis_clahe",
        "zs_large_vis_tiled2x2", "zs_large_ir_tiled2x2",
        "ft_large_ir_none", "ft_large_ir_tiled2x2",
        "ft_large_vis_none",
    ]
    seq_summaries = {}
    for arm in all_arms:
        p = RES_DIR / arm
        if Path(f"{p}_per_box.csv").exists():
            seq_summaries[arm] = cluster_bootstrap_single(p)
            ov = seq_summaries[arm]["bins"]["overall"]
            print(f"[SEQ-BOOT] {arm:24s}: overall={ov['recall']:.4f} seq_ci95={ov['ci95_seq_cluster']} | fp/img={seq_summaries[arm]['fp_per_image']:.4f} {seq_summaries[arm]['fp_per_image_ci95_seq_cluster']}")
    with open(RES_DIR / "sequence_bootstrap_summaries.json", "w") as f:
        json.dump(seq_summaries, f, indent=2)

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
            comparisons[key] = paired_bootstrap_both(pa, pb)
            ov = comparisons[key]["bins"]["overall"]
            sm = comparisons[key]["bins"]["small_<64"]
            print(f"[PAIRED]   {key:24s}: overall Δ={ov['delta_a_minus_b']:+.4f} seq_ci={ov['delta_ci95_seq_cluster']} img_ci={ov['delta_ci95_image']} | "
                  f"small<64 Δ={sm['delta_a_minus_b']:+.4f} seq_ci={sm['delta_ci95_seq_cluster']} | FP/img Δ={comparisons[key]['fp_per_image_delta']:+.4f}")

    with open(RES_DIR / "paired_comparisons.json", "w") as f:
        json.dump(comparisons, f, indent=2)

    seq26 = analyze_seq26_day_vs_night(all_arms)
    with open(RES_DIR / "seq26_day_vs_night.json", "w") as f:
        json.dump(seq26, f, indent=2)
    print("\n[SEQ 26 SAME-CAMERA DAY vs NIGHT]")
    print("  image_counts:", seq26["image_counts"])
    for arm, st in seq26["arms"].items():
        print(f"  {arm:24s}: day(>=90)={st['day_lum_ge90']['recall_overall']:.4f} (n={st['day_lum_ge90']['n_gt']}) | "
              f"mid(45..90)={st['dusk_mid_45_90']['recall_overall']:.4f} (n={st['dusk_mid_45_90']['n_gt']}) | "
              f"night(<45)={st['night_lum_lt45']['recall_overall']:.4f} (n={st['night_lum_lt45']['n_gt']})")

    # Export pod_table.detect.json (exact BUILD_SPEC section 6 format)
    zs_vis = load_json_if_exists(RES_DIR / "zs_large_vis_none_metrics.json")
    zs_ir = load_json_if_exists(RES_DIR / "zs_large_ir_none_metrics.json")
    ft_ir = load_json_if_exists(RES_DIR / "ft_large_ir_none_metrics.json")
    ft_vis = load_json_if_exists(RES_DIR / "ft_large_vis_none_metrics.json")
    assert zs_vis is not None and zs_ir is not None

    vis_arm = "ft_large_vis_none" if ft_vis is not None else "zs_large_vis_none"
    ir_arm = "ft_large_ir_none" if ft_ir is not None else "zs_large_ir_none"
    vis_for_pod = ft_vis if ft_vis is not None else zs_vis
    ir_for_pod = ft_ir if ft_ir is not None else zs_ir

    def extract_six(metrics_json, arm_key):
        b = metrics_json["metrics_all"]["bins"]
        sb = seq_summaries[arm_key]["bins"]
        vals = [b[k]["recall"] for k in SIX_BINS]
        ns = [b[k]["n_boxes"] for k in SIX_BINS]
        ci_seq = [sb[k]["ci95_seq_cluster"] for k in SIX_BINS]
        ci_img = [b[k]["ci95"] for k in SIX_BINS]
        return vals, ns, ci_seq, ci_img

    nc_vals, nc_n, nc_ci_seq, nc_ci_img = extract_six(vis_for_pod, vis_arm)
    ir_vals, ir_n, ir_ci_seq, ir_ci_img = extract_six(ir_for_pod, ir_arm)
    zs_vis_vals, _, zs_vis_ci_seq, zs_vis_ci_img = extract_six(zs_vis, "zs_large_vis_none")
    zs_ir_vals, _, zs_ir_ci_seq, zs_ir_ci_img = extract_six(zs_ir, "zs_large_ir_none")

    day_assumed = [0.30, 0.60, 0.80, 0.90, 0.92, 0.95]
    dusk_assumed = [round(0.5 * (d + nc), 4) for d, nc in zip(day_assumed, nc_vals)]

    pod_table = {
        "placeholder": False,
        "source": (
            f"Measured on LLVIP test (3,463 paired 1280x1024 images across 7 disjoint sequences, 8,302 person boxes) "
            f"with RF-DETR Large (704x704), IoU 0.5, frozen threshold {zs_vis['threshold']} (chosen on LLVIP train_val). "
            f"night_colour={'fine-tuned' if ft_vis else 'zero-shot COCO'} LLVIP visible; "
            f"infrared={'fine-tuned' if ft_ir else 'zero-shot COCO'} LLVIP infrared. "
            f"Primary ci95 is sequence-cluster bootstrap (7 sequences); ci95_image_level also provided. "
            f"day and dusk are ASSUMPTIONS (LLVIP has no full daytime set; see seq26_day_vs_night for same-camera reference)."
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
            "night_colour": nc_ci_seq,
            "infrared": ir_ci_seq,
        },
        "ci95_image_level": {
            "night_colour": nc_ci_img,
            "infrared": ir_ci_img,
            "night_colour_zeroshot": zs_vis_ci_img,
            "infrared_zeroshot": zs_ir_ci_img,
        },
        "ci95_zeroshot_seq_cluster": {
            "night_colour": zs_vis_ci_seq,
            "infrared": zs_ir_ci_seq,
        },
        "fp_per_image": {
            "night_colour": vis_for_pod["metrics_all"]["fp_per_image"],
            "infrared": ir_for_pod["metrics_all"]["fp_per_image"],
            "night_colour_zeroshot": zs_vis["metrics_all"]["fp_per_image"],
            "infrared_zeroshot": zs_ir["metrics_all"]["fp_per_image"],
        },
        "assumptions": {
            "day": "ASSUMPTION (unmeasured across height bins; spec P2 reference 0.90 for >64px; see seq26_day_vs_night.json for single-camera daylight frames in LLVIP seq 26).",
            "dusk": "ASSUMPTION (linear midpoint between assumed day and measured night_colour; no labelled dusk set).",
            "tiny_n_bin_lt32": "LLVIP test has only n=3 person boxes with height <32px; rate in bin 0 (<32px) is statistically unreliable and flagged tiny_n.",
            "small_box_edge_truncation": "Visual inspection of LLVIP overlays confirms many <64px boxes are frame-edge-truncated pedestrians rather than distant full-body children.",
            "cluster_bootstrap": "Frames within each LLVIP sequence are consecutive video frames, so primary ci95 resamples the 7 test sequences (wider, honest intervals).",
        },
    }
    with open(CONTRACTS_DIR / "pod_table.detect.json", "w") as f:
        json.dump(pod_table, f, indent=2)
    print(f"\n[EXPORT] Wrote {CONTRACTS_DIR}/pod_table.detect.json")

    # Plot 1: Recall by height bin (with sequence-cluster 95% CIs)
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    x = np.arange(len(SIX_BINS))
    plot_arms = [
        ("Zero-shot Visible (704px)", zs_vis, "zs_large_vis_none", "#1f77b4", "-o", -0.10),
        ("Zero-shot Infrared (704px)", zs_ir, "zs_large_ir_none", "#d62728", "--s", 0.0),
    ]
    if ft_ir is not None:
        plot_arms.append(("Fine-tuned Infrared (704px)", ft_ir, "ft_large_ir_none", "#2ca02c", "-^", 0.10))
    if ft_vis is not None:
        plot_arms.append(("Fine-tuned Visible (704px)", ft_vis, "ft_large_vis_none", "#9467bd", "-d", 0.18))

    for label, mj, akey, color, fmt, off in plot_arms:
        vals, ns, ci_seq, _ = extract_six(mj, akey)
        y = np.array(vals, dtype=float)
        ylo = np.array([max(0.0, v - c[0]) for v, c in zip(vals, ci_seq)])
        yhi = np.array([max(0.0, c[1] - v) for v, c in zip(vals, ci_seq)])
        ax.errorbar(x + off, y, yerr=[ylo, yhi], fmt=fmt, color=color, capsize=4, linewidth=2, markersize=6, label=label)

    ax.set_xticks(x)
    ax.set_xticklabels([f"{b}\n(n={n}{'*' if n < 20 else ''})" for b, n in zip(SIX_BINS, nc_n)])
    ax.set_ylabel("Person Recall @ IoU 0.5 (95% seq-cluster CI)")
    ax.set_xlabel("GT Box Height Bin (px)   [* tiny n < 20, unreliable]")
    ax.set_ylim(-0.02, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    ax.set_title(f"LLVIP Test Recall by Height — RF-DETR Large (704x704, frozen th={zs_vis['threshold']})")
    fig.tight_layout()
    fig.savefig(RES_DIR / "recall_by_height_regime.png", dpi=150)
    plt.close(fig)

    # Plot 2: Brightening & Tiling paired delta recall (seq-cluster CIs)
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    ax0 = axes[0]
    for key, label, col, off in [
        ("bright_gamma05_vs_none", "Gamma 0.5 - None", "#ff7f0e", -0.15),
        ("bright_clahe_vs_none", "CLAHE-L - None", "#17becf", 0.15),
    ]:
        if key in comparisons:
            bs = comparisons[key]["bins"]
            d = np.array([bs[b]["delta_a_minus_b"] * 100 for b in SIX_BINS[1:]])
            lo = np.array([max(0.0, (bs[b]["delta_a_minus_b"] - bs[b]["delta_ci95_seq_cluster"][0]) * 100) for b in SIX_BINS[1:]])
            hi = np.array([max(0.0, (bs[b]["delta_ci95_seq_cluster"][1] - bs[b]["delta_a_minus_b"]) * 100) for b in SIX_BINS[1:]])
            ax0.errorbar(np.arange(len(SIX_BINS) - 1) + off, d, yerr=[lo, hi], fmt="o", color=col, capsize=4, label=label)
    ax0.axhline(0, color="black", linewidth=1)
    ax0.axhline(3.0, color="green", linestyle="--", linewidth=1, label="+3 pt adopt bar")
    ax0.set_xticks(np.arange(len(SIX_BINS) - 1))
    ax0.set_xticklabels(SIX_BINS[1:])
    ax0.set_ylabel("Paired Δ Recall (pp, 95% seq-cluster CI)")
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
            lo = np.array([max(0.0, (bs[b]["delta_a_minus_b"] - bs[b]["delta_ci95_seq_cluster"][0]) * 100) for b in SIX_BINS[1:]])
            hi = np.array([max(0.0, (bs[b]["delta_ci95_seq_cluster"][1] - bs[b]["delta_a_minus_b"]) * 100) for b in SIX_BINS[1:]])
            ax1.errorbar(np.arange(len(SIX_BINS) - 1) + off, d, yerr=[lo, hi], fmt="s", color=col, capsize=4, label=label)
    ax1.axhline(0, color="black", linewidth=1)
    ax1.set_xticks(np.arange(len(SIX_BINS) - 1))
    ax1.set_xticklabels(SIX_BINS[1:])
    ax1.set_ylabel("Paired Δ Recall (pp, 95% seq-cluster CI)")
    ax1.set_title("2x2 Tiling (20% Overlap, NMS 0.5) vs Whole Image")
    ax1.grid(True, alpha=0.3)
    ax1.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(RES_DIR / "brightening_and_tiling_ablation.png", dpi=150)
    plt.close(fig)

    # Plot 3: P1 confusion matrix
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

    print("[DONE] Sequence-cluster bootstrap, Seq 26 day/night, plots, and pod_table exported.")


if __name__ == "__main__":
    main()
