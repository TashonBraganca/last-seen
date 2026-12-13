#!/usr/bin/env python3
"""
P1 Step 1: Light-Regime Classifier (day, night_colour, infrared; dusk interpolated).
Features: mean_luminance, mean_saturation, channel_agreement (R~=G~=B),
dark_pixel_share, bright_blob_count, bright_blob_area_share.
Trains StandardScaler + LogisticRegression on:
  - day: Market-1501 bounding_box_train (read-only from zip)
  - night_colour: LLVIP visible train_fit (scenes 01..15)
  - infrared: LLVIP infrared train_fit (scenes 01..15)
Evaluates on strictly held-out test splits:
  - day: Market-1501 bounding_box_test (disjoint identities)
  - night_colour: LLVIP visible test (disjoint scenes 19..24, 26)
  - infrared: LLVIP infrared test (disjoint scenes 19..24, 26)
Also runs a grayscale-daylight stress test proving grayscale alone is weak evidence of infrared.
"""
import io
import json
import time
import zipfile
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

WORK_DIR = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))

LLVIP_DIR = WORK_DIR / "detect/data/LLVIP"
SPLITS_PATH = Path("results/detect/llvip_splits.json")
MARKET_ZIP = WORK_DIR / "reid/data/Market-1501-v15.09.15.zip"
OUT_DIR = WORK_DIR / "detect/work/results"

FEATURE_NAMES = [
    "mean_luminance",
    "mean_saturation",
    "channel_agreement",
    "dark_pixel_share",
    "bright_blob_count_log1p",
    "bright_blob_area_share",
]
CLASSES = ["day", "night_colour", "infrared"]


def extract_regime_features(rgb_np: np.ndarray) -> np.ndarray:
    """Extract 6 light-regime features from an RGB uint8 image (downsampled to max 320px for speed)."""
    h, w = rgb_np.shape[:2]
    max_side = max(h, w)
    if max_side > 320:
        scale = 320.0 / max_side
        rgb_np = cv2.resize(rgb_np, (max(16, int(w * scale)), max(16, int(h * scale))), interpolation=cv2.INTER_AREA)

    r = rgb_np[:, :, 0].astype(np.float32)
    g = rgb_np[:, :, 1].astype(np.float32)
    b = rgb_np[:, :, 2].astype(np.float32)

    # Rec. 709 luminance in [0, 1]
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0
    mean_lum = float(lum.mean())
    dark_share = float((lum < 0.15).mean())

    # HSV saturation in [0, 1]
    hsv = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2HSV)
    mean_sat = float(hsv[:, :, 1].mean() / 255.0)

    # Channel agreement R ~= G ~= B in [0, 1] (1.0 = exact grayscale)
    ch_diff = (np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / (3.0 * 255.0)
    ch_agree = float(1.0 - ch_diff.mean())

    # Bright point-light blobs (street lamps: lum > 0.90, small connected components <= 2% image area)
    bright_mask = (lum > 0.90).astype(np.uint8)
    n_labels, _, stats, _ = cv2.connectedComponentsWithStats(bright_mask, connectivity=8)
    total_px = float(lum.size)
    point_blobs = 0
    point_area = 0.0
    for lbl in range(1, n_labels):
        area = float(stats[lbl, cv2.CC_STAT_AREA])
        if 2.0 <= area <= 0.02 * total_px:
            point_blobs += 1
            point_area += area
    blob_count_log = float(np.log1p(point_blobs))
    blob_area_share = float(point_area / max(1.0, total_px))

    return np.array([mean_lum, mean_sat, ch_agree, dark_share, blob_count_log, blob_area_share], dtype=np.float32)


def main():
    t0 = time.time()
    rng = np.random.default_rng(42)

    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    train_fit_llvip = list(splits["train_fit"])
    test_llvip = list(splits["test"])

    # Sample balanced training set (2000 per class)
    tr_vis_sel = sorted(rng.choice(train_fit_llvip, size=2000, replace=False).tolist())
    tr_ir_sel = sorted(rng.choice(train_fit_llvip, size=2000, replace=False).tolist())

    with zipfile.ZipFile(MARKET_ZIP, "r") as zf:
        all_names = zf.namelist()
        mkt_tr = sorted([n for n in all_names if "bounding_box_train/" in n and n.endswith(".jpg")])
        mkt_te = sorted([n for n in all_names if "bounding_box_test/" in n and n.endswith(".jpg") and not Path(n).name.startswith("-1_")])
        tr_day_sel = sorted(rng.choice(mkt_tr, size=2000, replace=False).tolist())
        te_day_sel = sorted(rng.choice(mkt_te, size=2000, replace=False).tolist())

        # Verify zero identity overlap between Market train and test
        tr_ids = set(Path(n).name.split("_")[0] for n in tr_day_sel)
        te_ids = set(Path(n).name.split("_")[0] for n in te_day_sel)
        assert len(tr_ids & te_ids) == 0, f"Market-1501 ID overlap: {tr_ids & te_ids}"
        print(f"[P1] Market-1501 day: train={len(tr_day_sel)} ({len(tr_ids)} IDs), test={len(te_day_sel)} ({len(te_ids)} IDs), ID overlap=0")

        X_tr, y_tr = [], []
        for n in tr_day_sel:
            rgb = np.asarray(Image.open(io.BytesIO(zf.read(n))).convert("RGB"))
            X_tr.append(extract_regime_features(rgb))
            y_tr.append(0)

        X_te_day, X_te_day_gray = [], []
        for n in te_day_sel:
            rgb = np.asarray(Image.open(io.BytesIO(zf.read(n))).convert("RGB"))
            X_te_day.append(extract_regime_features(rgb))
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            gray_rgb = np.stack([gray, gray, gray], axis=-1)
            X_te_day_gray.append(extract_regime_features(gray_rgb))

    for fn in tr_vis_sel:
        rgb = np.asarray(Image.open(LLVIP_DIR / "visible/train" / fn).convert("RGB"))
        X_tr.append(extract_regime_features(rgb))
        y_tr.append(1)

    for fn in tr_ir_sel:
        rgb = np.asarray(Image.open(LLVIP_DIR / "infrared/train" / fn).convert("RGB"))
        X_tr.append(extract_regime_features(rgb))
        y_tr.append(2)

    X_tr = np.asarray(X_tr, dtype=np.float32)
    y_tr = np.asarray(y_tr, dtype=np.int64)

    # Held-out test: all 3463 LLVIP visible + all 3463 LLVIP infrared + 2000 Market-1501 day
    X_te = list(X_te_day)
    y_te = [0] * len(X_te_day)
    for fn in test_llvip:
        rgb = np.asarray(Image.open(LLVIP_DIR / "visible/test" / fn).convert("RGB"))
        X_te.append(extract_regime_features(rgb))
        y_te.append(1)
    for fn in test_llvip:
        rgb = np.asarray(Image.open(LLVIP_DIR / "infrared/test" / fn).convert("RGB"))
        X_te.append(extract_regime_features(rgb))
        y_te.append(2)

    X_te = np.asarray(X_te, dtype=np.float32)
    y_te = np.asarray(y_te, dtype=np.int64)
    X_te_day_gray = np.asarray(X_te_day_gray, dtype=np.float32)

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_te_s = scaler.transform(X_te)
    X_gray_s = scaler.transform(X_te_day_gray)

    clf = LogisticRegression(max_iter=1000, C=1.0, random_state=42)
    clf.fit(X_tr_s, y_tr)

    y_pred = clf.predict(X_te_s)
    cm = confusion_matrix(y_te, y_pred, labels=[0, 1, 2])
    acc = float((y_pred == y_te).mean())
    rep = classification_report(y_te, y_pred, target_names=CLASSES, output_dict=True)

    # Grayscale daylight stress test
    y_gray_pred = clf.predict(X_gray_s)
    gray_as_day = float((y_gray_pred == 0).mean())
    gray_as_night = float((y_gray_pred == 1).mean())
    gray_as_ir = float((y_gray_pred == 2).mean())

    feat_means = {}
    for ci, cname in enumerate(CLASSES):
        mask = (y_te == ci)
        feat_means[cname] = {fn: round(float(X_te[mask, fi].mean()), 4) for fi, fn in enumerate(FEATURE_NAMES)}

    out = {
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "classes": CLASSES,
        "feature_names": FEATURE_NAMES,
        "train_counts": {"day": 2000, "night_colour": 2000, "infrared": 2000},
        "test_counts": {"day": len(X_te_day), "night_colour": len(test_llvip), "infrared": len(test_llvip)},
        "accuracy": round(acc, 4),
        "confusion_matrix_rows_true_cols_pred": cm.tolist(),
        "classification_report": rep,
        "feature_means_test": feat_means,
        "grayscale_daylight_stress_test": {
            "n_images": len(X_te_day_gray),
            "pred_day_rate": round(gray_as_day, 4),
            "pred_night_colour_rate": round(gray_as_night, 4),
            "pred_infrared_rate": round(gray_as_ir, 4),
            "warning": "Grayscale alone is weak evidence of infrared: indoor scenes, monochrome cameras, and desaturated daylight footage share R~=G~=B with infrared.",
        },
        "limitations": [
            "No labelled dusk dataset available; dusk is represented as the probability transition band between day and night_colour.",
            "Day class uses Market-1501 person crops (64x128) rather than full-frame daytime CCTV (1280x1024), so scene-level features (bright point-light blobs, background luminance) are domain-shifted relative to full CCTV frames.",
            "Grayscale alone is weak evidence of infrared; do not trigger a clock-contradiction alert solely from R~=G~=B without luminance/scene corroboration.",
        ],
        "model_params": {
            "scaler_mean": [round(float(x), 6) for x in scaler.mean_],
            "scaler_scale": [round(float(x), 6) for x in scaler.scale_],
            "coef": [[round(float(v), 6) for v in row] for row in clf.coef_],
            "intercept": [round(float(v), 6) for v in clf.intercept_],
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with open(OUT_DIR / "p1_regime_classifier.json", "w") as f:
        json.dump(out, f, indent=2)

    print(f"\n[P1] Held-out accuracy = {acc:.4f} ({out['elapsed_sec']}s)")
    print("Confusion matrix (rows=true, cols=pred) [day, night_colour, infrared]:")
    for cname, row in zip(CLASSES, cm.tolist()):
        print(f"  {cname:>12s}: {row}")
    print("\nFeature means on held-out test:")
    for cname, fm in feat_means.items():
        print(f"  {cname:>12s}: {fm}")
    print(f"\n[STRESS TEST] Daylight converted to grayscale (R=G=B, n={len(X_te_day_gray)}):")
    print(f"  pred_day={gray_as_day:.4f}, pred_night_colour={gray_as_night:.4f}, pred_infrared={gray_as_ir:.4f}")
    print("  NOTE: Grayscale alone is weak evidence of infrared!")
    print(f"[DONE] Saved {OUT_DIR}/p1_regime_classifier.json")


if __name__ == "__main__":
    main()
