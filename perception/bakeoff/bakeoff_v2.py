"""Frozen Market-1501 bake-off and zero-shot clothing-colour evaluator."""

import argparse
import csv
import gzip
import hashlib
import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import reference_common as ref
from encoders_v2 import COLOUR_NAMES, MODEL_NAMES, load_colour, load_reid
from market import ROOT, LOWER, UPPER, attributes, split_test, split_validation, test_support
from metrics import (jaccard_scorer, multi_query, rerank_graph, retrieval,
                     sighting_expansion, summarize_reid, summarize_values, unit)


CONDITIONS = ("clean", "dim", "gray", "nir_proxy", "dim_gray")
HEIGHTS = (32, 48, 64, 128)
CELLS = tuple((condition, height) for condition in CONDITIONS for height in HEIGHTS)
VAL_CELLS = (("clean", 128),) + tuple((condition, height) for condition in CONDITIONS[1:]
                                     for height in (48, 64))
PRIMARY_CELLS = ("gray_48", "gray_64", "dim_gray_48", "dim_gray_64")
RERANK_SETTINGS = ((20, 6, 0.3), (20, 6, 0.6), (30, 6, 0.3), (30, 6, 0.6))
EXPANSION_WEIGHTS = (0.25, 0.5, 0.75)
TOP_K = 20
NOISE_BATCH = 256
FREE_BYTES = 20 * 1024**3
OWN_BYTES = 6_000_000_000
RESULTS = ROOT / "results/revision-1"
FEATURES = ROOT / "features/revision-1"
LOCK = ROOT / "PLAN.lock.revision-1"


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def provenance():
    hashes = {}
    for line in LOCK.read_text().splitlines():
        expected, separator, name = line.partition("  ")
        if separator and len(expected) == 64:
            assert digest(ROOT / name) == expected, f"Locked file changed: {name}"
            hashes[name] = expected
    own = "code/" + Path(__file__).name
    required = ("PLAN.md", "PLAN.lock", "PLAN.revision-1.md", own, "code/market.py", "code/metrics.py", "code/encoders_v2.py",
                "code/reference_common.py", "validation_ids.json", "reference_baseline.json", "weights.json")
    assert all(name in hashes for name in required), "Incomplete plan lock"
    return {"eval_sha256": hashes[own], "plan_sha256": hashes["PLAN.md"],
            "plan_lock_sha256": digest(LOCK),
            "reference_transform_sha256": hashes["code/reference_common.py"]}


def base_doc(**fields):
    return {**provenance(), **fields}


def write_json(path, doc):
    with path.open("x") as f:
        json.dump(doc, f, indent=2, allow_nan=False)
        f.write("\n")


def read_json(path):
    doc = json.loads(path.read_text())
    assert doc["plan_lock_sha256"] == digest(LOCK), f"Unpinned result: {path}"
    return doc


def check_weights(name, enc):
    expected = json.loads((ROOT / "weights.json").read_text())[name]
    assert enc.load_info["sha256"] == expected["sha256"]
    if name == "clip_reid":
        source = ROOT.parent / "reid/weights/ViT-B-16.pt"
        expected_base = json.loads((ROOT / "weights.json").read_text())["clip_vit_b16"]["sha256"]
        assert digest(source) == expected_base


def check_storage(extra=0):
    free = shutil.disk_usage(ROOT).free
    assert free - extra >= FREE_BYTES, f"/dev/shm below reserve: {free=}, {extra=}"
    owned = int(subprocess.check_output(["du", "-sb", str(ROOT)]).split()[0])
    assert owned + extra < OWN_BYTES, f"Bake-off exceeds 6 GB: {owned=}, {extra=}"


@torch.inference_mode()
def extract(enc, images, condition, height, seed, flip=False, logits=False):
    features, augmented = [], []
    colour_total = torch.zeros(4, device="cuda")
    generator = torch.Generator(device="cuda")
    batch = enc.batch
    for i, pos in enumerate(range(0, len(images), NOISE_BATCH)):
        generator.manual_seed(seed + i * 100003)
        image = torch.from_numpy(images[pos:pos + NOISE_BATCH]).cuda().permute(0, 3, 1, 2).float() / 255
        crop = ref.apply_condition(ref.to_height(image, height), condition, generator)
        colour_total[:3] += crop.mean((2, 3)).sum(0)
        colour_total[3] += (crop.amax(dim=1) - crop.amin(dim=1)).mean((1, 2)).sum()
        for view in crop.split(batch):
            x = enc.preprocess(view)
            with torch.autocast("cuda", dtype=torch.float16):
                original = enc.forward(x)
                if flip:
                    folded = enc.forward(x.flip((-1,)))
            original = original.float()
            features.append((original if logits else unit(original)).cpu())
            if flip:
                augmented.append(unit(unit(original) + unit(folded)).cpu())
    features = torch.cat(features)
    assert torch.isfinite(features).all(), "Feature contains nonfinite entries"
    if not logits:
        assert (features.norm(dim=1) > 0.99).all(), "Feature failed normalization"
    stats = (colour_total / len(images)).cpu().numpy()
    record = {"mean_rgb": stats[:3].tolist(), "mean_luma": float(stats[:3] @ np.asarray(ref.LUMA)),
              "mean_chroma": float(stats[3])}
    if condition in ("gray", "nir_proxy", "dim_gray"):
        assert record["mean_chroma"] < 1e-6, record
    return features, torch.cat(augmented) if flip else None, record


def gallery_extract(enc, crops, condition, height, flip=False, logits=False):
    seed = 1000003 * (ref.CONDITIONS.index(condition) + 1) + height
    return extract(enc, crops.images, condition, height, seed, flip=flip, logits=logits)


def cache_path(split, name, cell):
    return FEATURES / f"{split}_{name}_{cell}.npz"


def save_features(split, name, cell, **vectors):
    arrays = {key: value.numpy().astype(np.float16) for key, value in vectors.items() if value is not None}
    check_storage(sum(array.nbytes for array in arrays.values()) + 4096)
    with cache_path(split, name, cell).open("xb") as file:
        np.savez(file, **arrays)
    return {key: torch.from_numpy(array) for key, array in arrays.items()}


def read_features(split, name, cell, field="feat"):
    with np.load(cache_path(split, name, cell), allow_pickle=False) as data:
        return torch.from_numpy(data[field])


def enough_coverage(metrics, cells):
    values = {(round(metrics[f"{c}_{h}"]["all"]["mAP"], 7), metrics[f"{c}_{h}"]["all"]["rank1"])
              for c, h in cells}
    assert len(values) > 1, "Identical scores across conditions"


def check_views(cell, current, seen):
    condition, height = cell.rsplit("_", 1)
    clean = seen.get("clean_" + height, seen.get("clean_128"))
    if clean is not None and condition in ("dim", "dim_gray"):
        assert current["mean_luma"] < clean["mean_luma"] - 0.05, (cell, current, clean)
    if clean is not None and condition in ("gray", "nir_proxy"):
        assert np.max(np.abs(np.asarray(current["mean_rgb"]) - clean["mean_rgb"])) > 1e-4
    seen[cell] = current


def csv_rows(writer, model, method, cell, query, values, reference=None, notes=None):
    if reference is None:
        reference = np.full_like(values, np.nan)
    if notes is None:
        notes = np.full(len(values), -1)
    for i, (ap, hit) in enumerate(values):
        ap_ref, hit_ref = reference[i]
        condition, height = cell.rsplit("_", 1)
        writer.writerow((model, method, condition, height, query.name[i], query.pid[i], query.camera[i],
                         f"{ap:.8f}" if np.isfinite(ap) else "", int(hit) if np.isfinite(hit) else "",
                         f"{ap_ref:.8f}" if np.isfinite(ap_ref) else "",
                         int(hit_ref) if np.isfinite(hit_ref) else "", int(notes[i])))


def query_csv(path):
    file = gzip.open(path, "xt", encoding="utf-8", newline="", compresslevel=5)
    writer = csv.writer(file)
    writer.writerow(("model", "method", "condition", "height", "query_id", "person_id", "camera",
                     "AP", "rank1_hit", "reference_AP", "reference_rank1_hit", "support_count_or_confirmed_rank"))
    return file, writer


def benchmark(split, name):
    if split == "validation":
        query, gallery, support = split_validation()
        chosen = None
        flip = True
        cells = VAL_CELLS
    else:
        chosen = authorized_test()
        assert name in chosen["candidates"]
        query, gallery = split_test()
        flip = name == chosen["primary_model"]
        support = test_support(query) if flip else None
        cells = CELLS
    attr = attributes(split)
    model = load_reid(name)
    check_weights(name, model)
    original, query_flip, _ = extract(model, query.images, "clean", 128, 7, flip=flip)
    q = save_features(split, name, "query", feat=original, flip=query_flip)["feat"]
    if support is not None:
        support_features, _, _ = extract(model, support.images, "clean", 128, 7)
        save_features(split, name, "support", feat=support_features)
    info = base_doc(split=split, model=name, load=model.load_info, image_batch=model.batch,
                    n_gallery=len(gallery), n_query=len(query), cells={}, pixels={})
    path = RESULTS / f"{split}_{name}_queries.csv.gz"
    file, writer = query_csv(path)
    with file:
        for condition, height in cells:
            start = time.monotonic()
            cell = f"{condition}_{height}"
            orig, mirrored, stats = gallery_extract(model, gallery, condition, height, flip=flip)
            g = save_features(split, name, cell, feat=orig, flip=mirrored)["feat"]
            check_views(cell, stats, info["pixels"])
            values = retrieval(g, q, query, gallery)
            aggregate = summarize_reid(values, query.pid, attr)
            if split == "test" and cell == "clean_128":
                assert aggregate["all"]["mAP"] <= 85, "Possible Market overlap: clean mAP >85"
            info["cells"][cell] = aggregate
            csv_rows(writer, name, "single_query", cell, query, values)
            print(split, name, cell, "seconds", round(time.monotonic() - start, 1),
                  "peak GPU bytes", torch.cuda.max_memory_allocated(), flush=True)
    enough_coverage(info["cells"], cells)
    info["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    write_json(RESULTS / f"{split}_{name}.json", info)


def baseline_gate():
    read_json(RESULTS / "selection.json")
    query, gallery = split_test()
    enc = load_reid("clip_reid")
    check_weights("clip_reid", enc)
    qf, _, _ = extract(enc, query.images, "clean", 128, 7)
    gf, _, _ = gallery_extract(enc, gallery, "clean", 128)
    values = retrieval(gf.half(), qf.half(), query, gallery)
    scores = np.mean(values, axis=0, dtype=np.float64) * 100
    reference = json.loads((ROOT / "reference_baseline.json").read_text())
    assert reference["common_sha256"] == digest(ROOT / "code/reference_common.py")
    assert reference["n_query"] == len(query) and reference["n_gallery"] == len(gallery)
    target = reference["cells"]["clean_128"]
    diffs = {"mAP": float(scores[0]) - target["mAP"], "rank1": float(scores[1]) - target["rank1"]}
    info = base_doc(test="CLIP-ReID clean 128px reproducibility gate", reference=target,
                    ours={"mAP": float(scores[0]), "rank1": float(scores[1])}, difference_pp=diffs,
                    tolerance_pp=0.5, passed=all(abs(v) <= 0.5 for v in diffs.values()),
                    peak_gpu_bytes=torch.cuda.max_memory_allocated(), load=enc.load_info)
    write_json(RESULTS / "baseline_gate.json", info)
    assert info["passed"], diffs


def authorized_test():
    chosen = read_json(RESULTS / "selection.json")
    check = read_json(RESULTS / "baseline_gate.json")
    assert check["passed"], "Baseline gate has not passed"
    for name, expected in chosen["validation_results_sha256"].items():
        assert digest(RESULTS / f"validation_{name}.json") == expected
    return chosen


def select(candidates):
    if "clip_reid" not in candidates or len(candidates) < 2:
        raise ValueError("Need CLIP-ReID and at least one challenger")
    validation = {name: read_json(RESULTS / f"validation_{name}.json") for name in candidates}
    means = {name: np.mean([entry["cells"][cell]["all"]["mAP"] for cell in PRIMARY_CELLS])
             for name, entry in validation.items()}
    scores = {name: tuple(entry["cells"][cell]["all"]["mAP"] for cell in PRIMARY_CELLS)
              for name, entry in validation.items()}
    assert len(set(scores.values())) == len(candidates), "Duplicate model outcomes"
    order = sorted(means, key=lambda name: (-means[name], -validation[name]["cells"]["clean_128"]["all"]["mAP"], name))
    best = order[0]
    query, gallery, _ = split_validation()
    q = read_features("validation", best, "query")
    reranks = {config: [] for config in RERANK_SETTINGS}
    expansions = {weight: [] for weight in EXPANSION_WEIGHTS}
    for cell in PRIMARY_CELLS:
        g = read_features("validation", best, cell)
        for k1, k2 in sorted({(config[0], config[1]) for config in reranks}):
            graph, distance_scale = rerank_graph(torch.cat((q, g)), k1, k2)
            for config, scores in reranks.items():
                if config[:2] == (k1, k2):
                    rank = jaccard_scorer(graph, distance_scale, len(query), config[-1])
                    scores.append(float(retrieval(g, q, query, gallery, rerank=rank)[:, 0].mean()))
        for weight, scores in expansions.items():
            after, before, rank = sighting_expansion(q, g, query, gallery, weight, TOP_K)
            eligible = (rank > 0) & np.isfinite(after[:, 0]) & np.isfinite(before[:, 0])
            assert eligible.any()
            scores.append(float(np.mean(after[eligible, 0] - before[eligible, 0])))
    selected_rerank = max(reranks, key=lambda config: float(np.mean(reranks[config])))
    selected_weight = max(expansions, key=lambda wt: float(np.mean(expansions[wt])))
    write_json(RESULTS / "selection.json", base_doc(
        candidates=order, primary_model=best, runner_up=order[1], validation_cells=PRIMARY_CELLS,
        model_validation_mean_mAP=means, model_validation_cell_mAP=scores_for(validation, PRIMARY_CELLS),
        validation_results_sha256={name: digest(RESULTS / f"validation_{name}.json") for name in candidates},
        rerank={"k1": selected_rerank[0], "k2": selected_rerank[1], "original_weight": selected_rerank[2]},
        rerank_validation_mAP={str(k): 100 * float(np.mean(v)) for k, v in reranks.items()},
        expansion={"top_k": TOP_K, "confirmed_weight": selected_weight},
        expansion_validation_gain_mAP={str(k): 100 * float(np.mean(v)) for k, v in expansions.items()},
        peak_gpu_bytes=torch.cuda.max_memory_allocated()))


def scores_for(validation, cells):
    return {name: {cell: doc["cells"][cell]["all"]["mAP"] for cell in cells}
            for name, doc in validation.items()}


def technique_grid():
    chosen = authorized_test()
    model, other = chosen["primary_model"], chosen["runner_up"]
    assert all((RESULTS / f"test_{name}.json").is_file() for name in chosen["candidates"])
    query, gallery = split_test()
    support = test_support(query)
    attr = attributes("test")
    q = read_features("test", model, "query")
    other_q = read_features("test", other, "query")
    mirrored_q = read_features("test", model, "query", "flip")
    extra = read_features("test", model, "support")
    pooled, pooled_n = multi_query(q, query, extra, support)
    parameters = chosen["rerank"]
    info = base_doc(model=model, runner_up=other, settings=chosen, cells={},
                    multi_query={"support_crops": len(support), "queries_with_support": int((pooled_n > 1).sum())})
    file, writer = query_csv(RESULTS / "test_techniques_queries.csv.gz")
    with file:
        for condition, height in CELLS:
            start = time.monotonic()
            cell = f"{condition}_{height}"
            g = read_features("test", model, cell)
            baseline = retrieval(g, q, query, gallery)
            scores = {
                "flip_tta": (retrieval(read_features("test", model, cell, "flip"), mirrored_q, query, gallery),
                             baseline, None),
                "multi_query": (retrieval(g, pooled, query, gallery), baseline, pooled_n),
            }
            other_g = read_features("test", other, cell)
            scores["ensemble"] = (retrieval(torch.cat((unit(g), unit(other_g)), dim=1),
                                             torch.cat((unit(q), unit(other_q)), dim=1), query, gallery),
                                   baseline, None)
            graph, distance_scale = rerank_graph(torch.cat((q, g)), parameters["k1"], parameters["k2"])
            rerank = jaccard_scorer(graph, distance_scale, len(query), parameters["original_weight"])
            scores["k_reciprocal"] = (retrieval(g, q, query, gallery, rerank=rerank), baseline, None)
            if condition != "clean":
                for key, remove_camera in (("confirmed_expansion", False), ("expansion_unseen_camera", True)):
                    scores[key] = sighting_expansion(
                        q, g, query, gallery, chosen["expansion"]["confirmed_weight"],
                        chosen["expansion"]["top_k"], remove_camera=remove_camera,
                    )
            cell_results = {}
            for method, (value, control, notes) in scores.items():
                summary = summarize_reid(value, query.pid, attr, comparator=control)
                if method.startswith(("confirmed_", "expansion_")):
                    eligible = (notes > 0) & np.isfinite(value[:, 0]) & np.isfinite(control[:, 0])
                    summary["confirmed_top_k"] = int((notes > 0).sum())
                    summary["confirmation_rate"] = float((notes > 0).mean())
                    summary["confirmed_with_remaining_match"] = int(eligible.sum())
                    summary["confirmed_only_gain"] = summarize_reid(
                        value[eligible] - control[eligible], query.pid[eligible], attr,
                    )
                cell_results[method] = summary
                csv_rows(writer, model, method, cell, query, value, control, notes)
            info["cells"][cell] = cell_results
            print("techniques", cell, "seconds", round(time.monotonic() - start, 1),
                  "peak GPU bytes", torch.cuda.max_memory_allocated(), flush=True)
    info["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    write_json(RESULTS / "test_techniques.json", info)


def paired_models():
    chosen = authorized_test()
    query, _ = split_test()
    attr = attributes("test")
    model_arrays = {}
    for model in chosen["candidates"]:
        by_cell = {f"{c}_{h}": [] for c, h in CELLS}
        with gzip.open(RESULTS / f"test_{model}_queries.csv.gz", "rt", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = f"{row['condition']}_{row['height']}"
                i = len(by_cell[key])
                assert row["query_id"] == query.name[i]
                by_cell[key].append((float(row["AP"]), float(row["rank1_hit"])))
        model_arrays[model] = {cell: np.asarray(values) for cell, values in by_cell.items()}
    output = {}
    for i, left in enumerate(chosen["candidates"]):
        for right in chosen["candidates"][i + 1:]:
            comparison = {}
            both_equal = True
            for condition, height in CELLS:
                key = f"{condition}_{height}"
                first, second = model_arrays[left][key], model_arrays[right][key]
                if not np.array_equal(first, second):
                    both_equal = False
                comparison[key] = summarize_reid(first - second, query.pid, attr)
            assert not both_equal, f"{left} and {right} produced identical rankings"
            output[f"{left}_minus_{right}"] = comparison
    write_json(RESULTS / "test_paired_models.json", base_doc(comparisons=output))


def colour_grid(name):
    authorized_test()
    _, gallery = split_test()
    attrs = attributes("test")
    mask = np.asarray([pid in attrs for pid in gallery.pid])
    # Keep the full gallery in transform batches so the dim noise is identical to retrieval.
    labels = np.asarray([attrs[pid][1:] for pid in gallery.pid[mask]])
    prompts = [f"a photo of a person wearing a {colour} top" for colour in UPPER]
    prompts += [f"a photo of a person in {colour} lower-body clothing" for colour in LOWER]
    enc = load_colour(name, prompts)
    check_weights(name, enc)
    info = base_doc(model=name, load=enc.load_info, prompts=prompts, cells={}, pixels={},
                    gallery_with_attributes=int(mask.sum()), gallery_images=len(gallery))
    for condition, height in CELLS:
        start = time.monotonic()
        cell = f"{condition}_{height}"
        logits, _, stats = gallery_extract(enc, gallery, condition, height, logits=True)
        check_views(cell, stats, info["pixels"])
        logits = logits[torch.from_numpy(mask)]
        result = {}
        for i, (side, slice_, palette) in enumerate((
            ("upper", slice(None, len(UPPER)), UPPER), ("lower", slice(len(UPPER), None), LOWER),
        )):
            truth = labels[:, i]
            valid = truth >= 0
            conf, pred = F.softmax(logits[:, slice_], dim=1).max(dim=1)
            predicted = pred.numpy()
            correct = predicted == truth
            confident_wrong = (conf.numpy() > 0.5) & ~correct
            pids = gallery.pid[mask][valid]
            scores = np.column_stack((correct[valid], confident_wrong[valid])).astype(float)
            stats = summarize_values(scores, pids, ("accuracy", "confident_wrong"))
            class_totals = np.bincount(truth[valid], minlength=len(palette))
            class_right = np.bincount(truth[valid & correct], minlength=len(palette))
            populated = class_totals > 0
            stats["mean_per_colour_accuracy"] = float(100 * np.mean(class_right[populated] / class_totals[populated]))
            stats["majority_baseline"] = float(100 * class_totals.max() / class_totals.sum())
            stats["uniform_chance"] = 100 / len(palette)
            stats["label_counts"] = dict(zip(palette, class_totals.tolist()))
            if condition in ("gray", "dim_gray"):
                assert stats["accuracy"] <= 90, "Greyscale colour alarm"
            result[side] = stats
        info["cells"][cell] = result
        print("colour", name, cell, "seconds", round(time.monotonic() - start, 1),
              "peak GPU bytes", torch.cuda.max_memory_allocated(), flush=True)
    info["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    write_json(RESULTS / f"test_colour_{name}.json", info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("validation", "select", "gate", "test", "techniques", "paired", "colour"))
    parser.add_argument("--model", choices=MODEL_NAMES + COLOUR_NAMES)
    parser.add_argument("--candidates", nargs="+", choices=MODEL_NAMES)
    args = parser.parse_args()
    doc = provenance()
    print(json.dumps({"phase": args.phase, "model": args.model, **doc}), flush=True)
    check_storage()
    if args.phase != "paired":
        torch.cuda.set_per_process_memory_fraction(1.5 / 46.0)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    if args.phase in ("validation", "test"):
        benchmark(args.phase, args.model)
    elif args.phase == "select":
        select(args.candidates)
    elif args.phase == "gate":
        baseline_gate()
    elif args.phase == "techniques":
        technique_grid()
    elif args.phase == "paired":
        paired_models()
    elif args.phase == "colour":
        colour_grid(args.model)


if __name__ == "__main__":
    main()

