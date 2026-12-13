"""Recovery table exporter into a fresh directory with float32-safe tolerance and colour-age CSV."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


AGE_STRATA = ("all", "young", "teenager", "adult", "old", "unknown")
COUNT_FIELDS = ("n_queries", "n_ids")
SCORE_NAMES = ("rank1", "mAP")
SCORE_FIELDS = tuple(col for metric in SCORE_NAMES for col in (metric, metric + "_lo", metric + "_hi"))


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def write_rows(path, fields, rows):
    with path.open("x", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def columns(values, metrics=SCORE_NAMES, prefix=""):
    result = {prefix + key: values[key] for key in COUNT_FIELDS}
    for key in metrics:
        ci = values.get(key + "_ci95") or [None, None]
        result.update({prefix + key: values[key], prefix + key + "_lo": ci[0],
                       prefix + key + "_hi": ci[1]})
    return result


def cell_fields(cell):
    condition, height = cell.rsplit("_", 1)
    return {"condition": condition, "height_px": int(height)}


def audit_scores(path, expected, technique=False, tol=0.0005):
    by_cell = defaultdict(list)
    count = 0
    max_diff_f64 = 0.0
    max_diff_f32 = 0.0
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["method"], f"{row['condition']}_{row['height']}")
            sample = tuple(float(row[k]) if row[k] else np.nan
                           for k in ("rank1_hit", "AP", "reference_rank1_hit", "reference_AP"))
            by_cell[key].append(sample)
            count += 1
    for (method, cell), rows in by_cell.items():
        sample = np.asarray(rows, dtype=np.float64)
        sample32 = sample.astype(np.float32)
        stats = expected[cell][method] if technique else expected[cell]
        observed = np.isfinite(sample[:, :2]).all(1)
        assert len(sample) == 3368 and observed.sum() == stats["all"]["n_queries"]
        for index, key in enumerate(SCORE_NAMES):
            d64 = abs(100.0 * float(np.mean(sample[observed, index])) - stats["all"][key])
            d32 = abs(100.0 * float(np.mean(sample32[observed, index])) - stats["all"][key])
            max_diff_f64 = max(max_diff_f64, d64)
            max_diff_f32 = max(max_diff_f32, d32)
            assert d64 < tol, (method, cell, key, d64, d32)
            if technique:
                diff = sample[:, index] - sample[:, index + 2]
                keep = np.isfinite(diff)
                assert keep.sum() == stats["paired_gain"]["all"]["n_queries"]
                want = stats["paired_gain"]["all"][key]
                gd64 = abs(100.0 * float(np.mean(diff[keep])) - want)
                max_diff_f64 = max(max_diff_f64, gd64)
                assert gd64 < tol, (method, cell, key, "gain", gd64)
    expected_cells = sum(len(methods) for methods in expected.values()) if technique else len(expected)
    assert len(by_cell) == expected_cells
    return {"rows": count, "max_abs_diff_f64_pp": max_diff_f64, "max_abs_diff_f32_pp": max_diff_f32}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    root = args.results
    out = args.outdir
    out.mkdir(parents=False, exist_ok=False)

    baseline = read(root / "baseline_gate.json")
    assert baseline["passed"]
    eval_hash, lock_hash = baseline["eval_sha256"], baseline["plan_lock_sha256"]

    def consistent(file):
        doc = read(root / file)
        assert doc["eval_sha256"] == eval_hash and doc["plan_lock_sha256"] == lock_hash
        return doc

    selection = consistent("selection.json")
    assert len(selection["candidates"]) == 4
    results, paired, techniques, colours, colour_ages = [], [], [], [], []
    peaks = {"baseline_gate": baseline["peak_gpu_bytes"], "selection": selection["peak_gpu_bytes"]}
    verified = {}
    for name in selection["candidates"]:
        val_file = root / f"validation_{name}.json"
        assert digest(val_file) == selection["validation_results_sha256"][name]
        val_doc = consistent(val_file.name)
        peaks[f"validation_{name}"] = val_doc["peak_gpu_bytes"]
        doc = consistent(f"test_{name}.json")
        peaks[name] = doc["peak_gpu_bytes"]
        assert len(doc["cells"]) == 20
        verified[name] = audit_scores(root / f"test_{name}_queries.csv.gz", doc["cells"])
        for cell, stratum in doc["cells"].items():
            for age in AGE_STRATA:
                results.append({"model": name, **cell_fields(cell), "age": age, **columns(stratum[age])})
    write_rows(out / "bakeoff.csv", ("model", "condition", "height_px", "age") + COUNT_FIELDS + SCORE_FIELDS,
               results)

    doc = consistent("test_paired_models.json")
    assert len(doc["comparisons"]) == 6
    for models, cells in doc["comparisons"].items():
        left, right = models.split("_minus_")
        assert len(cells) == 20
        for cell, stratum in cells.items():
            for age in AGE_STRATA:
                paired.append({"left_model": left, "right_model": right, **cell_fields(cell),
                               "age": age, **columns(stratum[age], prefix="gain_")})
    write_rows(out / "paired_models.csv", ("left_model", "right_model", "condition", "height_px", "age") +
               tuple("gain_" + field for field in COUNT_FIELDS + SCORE_FIELDS), paired)

    doc = consistent("test_techniques.json")
    assert len(doc["cells"]) == 20
    peaks["techniques"] = doc["peak_gpu_bytes"]
    verified["techniques"] = audit_scores(root / "test_techniques_queries.csv.gz", doc["cells"], technique=True)
    big_gains = []
    for cell, methods in doc["cells"].items():
        for method, stratum in methods.items():
            for age in AGE_STRATA:
                technical = {"model": doc["model"], "method": method, **cell_fields(cell), "age": age,
                             **columns(stratum[age]), **columns(stratum["paired_gain"][age], prefix="gain_")}
                if "confirmed_only_gain" in stratum:
                    technical.update(columns(stratum["confirmed_only_gain"][age], prefix="confirmed_gain_"))
                techniques.append(technical)
                for scope in ("paired_gain", "confirmed_only_gain"):
                    stat = stratum.get(scope, {}).get(age, {})
                    for metric in SCORE_NAMES:
                        gain = stat.get(metric)
                        if gain is not None and gain > 20:
                            big_gains.append({"cell": cell, "method": method, "age": age, "scope": scope,
                                              "metric": metric, "gain_pp": gain, "n_ids": stat["n_ids"]})
    write_rows(out / "techniques.csv", ("model", "method", "condition", "height_px", "age") + COUNT_FIELDS +
               SCORE_FIELDS + tuple(prefix + field for prefix in ("gain_", "confirmed_gain_")
                                    for field in COUNT_FIELDS + SCORE_FIELDS), techniques)

    colour_metrics = ("accuracy", "confident_wrong")
    names = tuple(col for metric in colour_metrics for col in (metric, metric + "_lo", metric + "_hi"))
    references = ("mean_per_colour_accuracy", "majority_baseline", "uniform_chance")
    colour_age_checks = {}
    for model in ("clip_vit_b16", "siglip2_base"):
        doc = consistent(f"test_colour_{model}.json")
        peaks[model] = doc["peak_gpu_bytes"]
        assert len(doc["cells"]) == 20
        age_doc = consistent(f"test_colour_age_{model}.json")
        peaks[f"colour_age_{model}"] = age_doc["peak_gpu_bytes"]
        assert len(age_doc["cells"]) == 20
        max_age_diff = 0.0
        for cell, sides in doc["cells"].items():
            for side, values in sides.items():
                colours.append({"model": model, **cell_fields(cell), "side": side,
                                **columns(values, metrics=colour_metrics),
                                **{key: values[key] for key in references}})
                age_sides = age_doc["cells"][cell][side]
                for metric in colour_metrics:
                    d = abs(age_sides["all"][metric] - values[metric])
                    max_age_diff = max(max_age_diff, d)
                    assert d <= 0.0001
                for age in AGE_STRATA:
                    av = age_sides[age]
                    colour_ages.append({
                        "model": model, **cell_fields(cell), "side": side, "age": age,
                        **columns(av, metrics=colour_metrics),
                        "mean_per_colour_accuracy": av["mean_per_colour_accuracy"],
                        "majority_baseline": av["majority_baseline"],
                    })
        colour_age_checks[model] = {"max_abs_diff_vs_original_pp": max_age_diff}
    write_rows(out / "clothing_colour.csv", ("model", "condition", "height_px", "side") +
               COUNT_FIELDS + names + references, colours)
    write_rows(out / "clothing_colour_age.csv", ("model", "condition", "height_px", "side", "age") +
               COUNT_FIELDS + names + ("mean_per_colour_accuracy", "majority_baseline"), colour_ages)

    audit = {
        "eval_sha256": eval_hash,
        "plan_lock_sha256": lock_hash,
        "gate_passed": baseline["passed"],
        "verified_per_query_rows": verified,
        "colour_age_agreement": colour_age_checks,
        "table_rows": {
            "bakeoff": len(results),
            "paired_models": len(paired),
            "techniques": len(techniques),
            "clothing_colour": len(colours),
            "clothing_colour_age": len(colour_ages),
        },
        "peak_gpu_bytes_by_run": peaks,
        "maximum_allocated_gpu_bytes": max(peaks.values()),
        "gain_over_20pp": big_gains,
    }
    with (out / "audit.json").open("x") as f:
        json.dump(audit, f, indent=2)
    print(json.dumps({k: v for k, v in audit.items() if k != "gain_over_20pp"}, indent=2))
    print(f"Gain alarm rows: {len(big_gains)} (all-age: {sum(1 for x in big_gains if x['age'] == 'all')})")


if __name__ == "__main__":
    main()
