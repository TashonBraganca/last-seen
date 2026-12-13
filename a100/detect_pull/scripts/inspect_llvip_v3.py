import os, json, glob, time, hashlib, csv
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from scipy.fft import dct

LLVIP_DIR = Path("/dev/shm/last-seen-hack/detect/data/LLVIP")
OUT_DIR = Path("/dev/shm/last-seen-hack/detect/work/results")
OVERLAY_DIR = OUT_DIR / "overlays"
OVERLAY_DIR.mkdir(parents=True, exist_ok=True)

HEIGHT_BINS = [(0, 32, "<32"), (32, 48, "32-48"), (48, 64, "48-64"), (64, 96, "64-96"), (96, 128, "96-128"), (128, 10000, ">128")]

def height_to_bin(h):
    for lo, hi, name in HEIGHT_BINS:
        if lo <= h < hi:
            return name
    return ">128"

def parse_voc_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()
    sz = root.find("size")
    w = int(sz.find("width").text)
    h = int(sz.find("height").text)
    boxes = []
    classes = []
    for obj in root.findall("object"):
        cls = obj.find("name").text.strip()
        bb = obj.find("bndbox")
        x1 = float(bb.find("xmin").text)
        y1 = float(bb.find("ymin").text)
        x2 = float(bb.find("xmax").text)
        y2 = float(bb.find("ymax").text)
        boxes.append([x1, y1, x2, y2])
        classes.append(cls)
    return w, h, boxes, classes

def compute_phash_and_tiny(img_path):
    with Image.open(img_path) as im:
        w, h = im.size
        g32 = np.asarray(im.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
        g16 = np.asarray(im.convert("L").resize((16, 16), Image.Resampling.BILINEAR), dtype=np.float32)
    d = dct(dct(g32, axis=0, norm="ortho"), axis=1, norm="ortho")
    low = d[:8, :8].flatten()
    med = np.median(low[1:])
    bits = (low > med).astype(np.uint8)
    val = np.uint64(0)
    for b in bits:
        val = (val << np.uint64(1)) | np.uint64(b)
    return w, h, val, g16.flatten()

def popcount64_matrix(test_hashes, train_hashes):
    def to_bits(arr):
        u8 = arr.view(np.uint8).reshape(-1, 8)
        return np.unpackbits(u8, axis=1).astype(np.float32)
    tb = to_bits(test_hashes)
    rb = to_bits(train_hashes)
    t_sum = tb.sum(axis=1, keepdims=True)
    r_sum = rb.sum(axis=1, keepdims=True).T
    dists = np.rint(t_sum + r_sum - 2.0 * (tb @ rb.T)).astype(np.int32)
    min_idx = np.argmin(dists, axis=1)
    min_dist = dists[np.arange(len(test_hashes)), min_idx]
    return min_dist, min_idx

def main():
    t0 = time.time()
    vis_train = sorted([p.name for p in (LLVIP_DIR / "visible/train").glob("*.jpg")])
    vis_test  = sorted([p.name for p in (LLVIP_DIR / "visible/test").glob("*.jpg")])
    ir_train  = sorted([p.name for p in (LLVIP_DIR / "infrared/train").glob("*.jpg")])
    ir_test   = sorted([p.name for p in (LLVIP_DIR / "infrared/test").glob("*.jpg")])

    print(f"Counts: vis_train={len(vis_train)}, vis_test={len(vis_test)}, ir_train={len(ir_train)}, ir_test={len(ir_test)}")
    assert vis_train == ir_train, "Train visible/infrared filename mismatch!"
    assert vis_test == ir_test, "Test visible/infrared filename mismatch!"

    overlap = sorted(set(vis_train) & set(vis_test))
    print(f"Train vs Test filename overlap count: {len(overlap)}")
    assert len(overlap) == 0, f"OVERLAP FOUND: {overlap[:10]}"

    train_prefixes = Counter(f[:2] for f in vis_train)
    test_prefixes = Counter(f[:2] for f in vis_test)
    shared_prefixes = sorted(set(train_prefixes) & set(test_prefixes))
    print("Train scene prefixes (first 2 chars):", dict(sorted(train_prefixes.items())))
    print("Test  scene prefixes (first 2 chars):", dict(sorted(test_prefixes.items())))
    print("Shared scene prefixes:", shared_prefixes)

    split_stats = {}
    all_ann = {}
    for split_name, fnames in [("train", vis_train), ("test", vis_test)]:
        bin_counts = Counter()
        cls_counts = Counter()
        img_sizes_xml = Counter()
        n_boxes = 0
        n_empty = 0
        heights = []
        for fn in fnames:
            stem = Path(fn).stem
            xml_path = LLVIP_DIR / "Annotations" / f"{stem}.xml"
            assert xml_path.exists(), f"Missing XML for {fn}"
            w, h, boxes, classes = parse_voc_xml(xml_path)
            img_sizes_xml[(w, h)] += 1
            if len(boxes) == 0:
                n_empty += 1
            person_boxes = []
            for b, c in zip(boxes, classes):
                cls_counts[c] += 1
                if c == "person":
                    bh = b[3] - b[1]
                    bin_counts[height_to_bin(bh)] += 1
                    heights.append(bh)
                    person_boxes.append(b)
            n_boxes += len(person_boxes)
            all_ann[stem] = {"width": w, "height": h, "boxes": person_boxes}
        st = {
            "n_images": len(fnames),
            "n_boxes": n_boxes,
            "n_empty_images": n_empty,
            "classes": dict(cls_counts),
            "xml_image_sizes": {f"{k[0]}x{k[1]}": v for k, v in img_sizes_xml.items()},
            "height_bin_counts": {name: bin_counts[name] for _, _, name in HEIGHT_BINS},
            "height_min": float(min(heights)) if heights else None,
            "height_median": float(np.median(heights)) if heights else None,
            "height_max": float(max(heights)) if heights else None,
        }
        split_stats[split_name] = st
        print(f"\n[{split_name}] images={len(fnames)}, person_boxes={n_boxes}, empty={n_empty}, classes={dict(cls_counts)}")
        print("  xml_sizes=", st["xml_image_sizes"])
        print("  height_bins=", st["height_bin_counts"])
        print(f"  height min/med/max={st['height_min']:.1f} / {st['height_median']:.1f} / {st['height_max']:.1f}")

    # Carve contiguous validation split from TRAIN by whole scene prefixes (~15% of train)
    sorted_train_scenes = sorted(train_prefixes.items(), key=lambda x: x[0])
    val_scenes = []
    val_count = 0
    target_val = int(0.15 * len(vis_train))
    for sc, cnt in reversed(sorted_train_scenes):
        if val_count < target_val:
            val_scenes.append(sc)
            val_count += cnt
    val_scenes = sorted(val_scenes)
    train_fit_files = [f for f in vis_train if f[:2] not in val_scenes]
    train_val_files = [f for f in vis_train if f[:2] in val_scenes]
    assert len(set(train_fit_files) & set(train_val_files)) == 0
    assert len(set(f[:2] for f in train_fit_files) & set(f[:2] for f in train_val_files)) == 0
    val_bin_counts = Counter()
    for fn in train_val_files:
        for b in all_ann[Path(fn).stem]["boxes"]:
            val_bin_counts[height_to_bin(b[3]-b[1])] += 1
    print(f"\nTrain/Val split by whole scene prefixes:")
    print(f"  train_fit: {len(train_fit_files)} images, scenes={sorted(set(f[:2] for f in train_fit_files))}")
    print(f"  train_val: {len(train_val_files)} images, scenes={val_scenes}, val_bins={dict(val_bin_counts)}")

    leakage = {}
    for mod in ["infrared", "visible"]:
        t1 = time.time()
        tr_hashes = np.zeros(len(vis_train), dtype=np.uint64)
        te_hashes = np.zeros(len(vis_test), dtype=np.uint64)
        tr_tiny = np.zeros((len(vis_train), 256), dtype=np.float32)
        te_tiny = np.zeros((len(vis_test), 256), dtype=np.float32)
        actual_sizes = Counter()
        for i, fn in enumerate(vis_train):
            w, h, ph, ty = compute_phash_and_tiny(LLVIP_DIR / mod / "train" / fn)
            actual_sizes[(w, h)] += 1
            tr_hashes[i] = ph
            tr_tiny[i] = ty
        for i, fn in enumerate(vis_test):
            w, h, ph, ty = compute_phash_and_tiny(LLVIP_DIR / mod / "test" / fn)
            actual_sizes[(w, h)] += 1
            te_hashes[i] = ph
            te_tiny[i] = ty

        min_ham, min_idx = popcount64_matrix(te_hashes, tr_hashes)
        l1_at_nn = np.mean(np.abs(te_tiny - tr_tiny[min_idx]), axis=1)

        hist = {
            "hamming_eq_0": int(np.sum(min_ham == 0)),
            "hamming_le_2": int(np.sum(min_ham <= 2)),
            "hamming_le_4": int(np.sum(min_ham <= 4)),
            "hamming_le_6": int(np.sum(min_ham <= 6)),
            "hamming_le_8": int(np.sum(min_ham <= 8)),
            "hamming_le_10": int(np.sum(min_ham <= 10)),
            "hamming_gt_10": int(np.sum(min_ham > 10)),
            "min_hamming_overall": int(np.min(min_ham)),
            "median_hamming": float(np.median(min_ham)),
            "p05_hamming": float(np.percentile(min_ham, 5)),
            "l1_lt_5_at_nn": int(np.sum(l1_at_nn < 5.0)),
            "l1_lt_10_at_nn": int(np.sum(l1_at_nn < 10.0)),
        }
        by_prefix = {}
        for sc in sorted(test_prefixes):
            idxs = [i for i, fn in enumerate(vis_test) if fn[:2] == sc]
            by_prefix[sc] = {
                "n": len(idxs),
                "min_ham": int(np.min(min_ham[idxs])),
                "median_ham": float(np.median(min_ham[idxs])),
                "le_6": int(np.sum(min_ham[idxs] <= 6)),
                "le_10": int(np.sum(min_ham[idxs] <= 10)),
            }
        order = np.argsort(min_ham)[:10]
        closest = [
            {
                "test": vis_test[int(i)],
                "nearest_train": vis_train[int(min_idx[i])],
                "hamming": int(min_ham[i]),
                "pixel_l1": round(float(l1_at_nn[i]), 2),
            }
            for i in order
        ]
        elapsed = round(time.time() - t1, 2)
        leakage[mod] = {
            "actual_image_sizes": {f"{k[0]}x{k[1]}": v for k, v in actual_sizes.items()},
            "summary": hist,
            "by_test_prefix": by_prefix,
            "closest_10_pairs": closest,
            "elapsed_sec": elapsed,
        }
        print(f"\n[{mod}] phash audit ({elapsed}s): sizes={leakage[mod]['actual_image_sizes']}")
        print("  summary=", hist)
        print("  by_test_prefix=", by_prefix)
        print("  closest 3=", closest[:3])

        with open(OUT_DIR / f"leakage_nn_{mod}.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["test_file", "nearest_train_file", "phash_hamming", "tiny16_l1"])
            for i, fn in enumerate(vis_test):
                w.writerow([fn, vis_train[int(min_idx[i])], int(min_ham[i]), round(float(l1_at_nn[i]), 3)])

    test_with_small = [fn for fn in vis_test if any((b[3]-b[1]) < 64 for b in all_ann[Path(fn).stem]["boxes"])]
    test_with_large = [fn for fn in vis_test if any((b[3]-b[1]) >= 128 for b in all_ann[Path(fn).stem]["boxes"])]
    sample_fns = []
    if test_with_small:
        sample_fns.extend([test_with_small[0], test_with_small[len(test_with_small)//2]])
    if test_with_large:
        sample_fns.extend([test_with_large[0], test_with_large[len(test_with_large)//2]])
    sample_fns = list(dict.fromkeys(sample_fns))[:4]
    overlay_files = []
    for fn in sample_fns:
        stem = Path(fn).stem
        boxes = all_ann[stem]["boxes"]
        for mod in ["visible", "infrared"]:
            im = Image.open(LLVIP_DIR / mod / "test" / fn).convert("RGB")
            draw = ImageDraw.Draw(im)
            for b in boxes:
                x1, y1, x2, y2 = b
                h = y2 - y1
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=3)
                draw.text((x1 + 2, max(0, y1 - 14)), f"h={h:.0f}px", fill=(255, 255, 0))
            out_p = OVERLAY_DIR / f"gt_overlay_{stem}_{mod}.png"
            im.resize((640, 512), Image.Resampling.BILINEAR).save(out_p)
            overlay_files.append(str(out_p))

    total_elapsed = round(time.time() - t0, 2)
    audit = {
        "llvip_dir": str(LLVIP_DIR),
        "filename_overlap_train_test": len(overlap),
        "train_scene_prefixes": dict(sorted(train_prefixes.items())),
        "test_scene_prefixes": dict(sorted(test_prefixes.items())),
        "shared_scene_prefixes": shared_prefixes,
        "splits_stats": split_stats,
        "train_val_split": {
            "val_scenes": val_scenes,
            "n_train_fit": len(train_fit_files),
            "n_train_val": len(train_val_files),
            "val_height_bins": {name: val_bin_counts[name] for _, _, name in HEIGHT_BINS},
        },
        "leakage": leakage,
        "overlay_files": overlay_files,
        "total_elapsed_sec": total_elapsed,
    }
    with open(OUT_DIR / "llvip_audit.json", "w") as f:
        json.dump(audit, f, indent=2)
    with open(OUT_DIR / "llvip_splits.json", "w") as f:
        json.dump({
            "train_fit": train_fit_files,
            "train_val": train_val_files,
            "test": vis_test,
            "val_scenes": val_scenes,
        }, f)
    print(f"\nSaved {OUT_DIR}/llvip_audit.json and {len(overlay_files)} overlays in {total_elapsed}s")

if __name__ == "__main__":
    main()
