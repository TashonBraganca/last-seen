"""Independently verify the confirmed-sighting ranking on a fixed test sample."""

import argparse
import csv
import gzip
import json
from pathlib import Path

import numpy as np


def load_crops(root):
    with np.load(root / "data/test.npz", allow_pickle=False) as data:
        keep = data["g_pids"] != -1
        return (data["q_names"], data["q_pids"], data["q_cams"],
                data["g_pids"][keep], data["g_cams"][keep])


def unit_feature(path):
    with np.load(path, allow_pickle=False) as data:
        x = data["feat"].astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def measure(sim, target, eligible):
    subset = np.flatnonzero(eligible)
    order = subset[np.argsort(-sim[subset], kind="stable")]
    where = np.flatnonzero(target[order])
    if not len(where):
        return None, None
    return float((np.arange(1, len(where) + 1) / (where + 1)).mean()), int(where[0] == 0)


def independent_rank(raw, q, g, target, invalid, cameras, review_size, weight, remove_cam):
    order = np.flatnonzero(~invalid)
    short = order[np.argsort(-raw[order], kind="stable")][:review_size]
    candidates = np.flatnonzero(target[short])
    allowed = ~invalid
    if not len(candidates):
        return measure(raw, target, allowed), measure(raw, target, allowed), 0
    i = short[candidates[0]]
    rank = 1 + int(candidates[0])
    if remove_cam:
        allowed = allowed & (cameras != cameras[i])
    else:
        allowed[i] = False
    updated = (1 - weight) * q + weight * g[i]
    expanded = g @ updated
    return measure(expanded, target, allowed), measure(raw, target, allowed), rank


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    root = args.root
    directory = root / "results/revision-1"
    selection = json.loads((directory / "selection.json").read_text())
    model = selection["primary_model"]
    qnames, qids, qcams, gids, gcams = load_crops(root)
    rng = np.random.default_rng(58)
    chosen_idx = np.sort(rng.choice(len(qnames), 96, replace=False))
    selected_names = {qnames[i]: i for i in chosen_idx}
    flags = {"confirmed_expansion": False, "expansion_unseen_camera": True}
    rows = {}
    with gzip.open(directory / "test_techniques_queries.csv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            key = (row["condition"] + "_" + row["height"], row["method"], row["query_id"])
            if row["method"] in flags and row["query_id"] in selected_names:
                rows[key] = row
    assert len(rows) == 16 * 2 * len(chosen_idx), len(rows)
    feature_dir = root / "features/revision-1"
    q = unit_feature(feature_dir / f"test_{model}_query.npz")
    discrepancies = []
    examined = 0
    for cell in sorted({key[0] for key in rows}):
        gallery = unit_feature(feature_dir / f"test_{model}_{cell}.npz")
        sim = q[chosen_idx] @ gallery.T
        for offset, i in enumerate(chosen_idx):
            target = gids == qids[i]
            invalid = target & (gcams == qcams[i])
            for method, remove_cam in flags.items():
                expanded, raw, position = independent_rank(
                    sim[offset], q[i], gallery, target, invalid, gcams, selection["expansion"]["top_k"],
                    selection["expansion"]["confirmed_weight"], remove_cam,
                )
                row = rows[cell, method, qnames[i]]
                want = [float(row[k]) if row[k] else None for k in ("AP", "rank1_hit", "reference_AP", "reference_rank1_hit")]
                expected_rank = int(row["support_count_or_confirmed_rank"])
                got = list(expanded + raw)
                if position != expected_rank or any(
                    (a is None) != (b is None) or
                    (a is not None and b is not None and abs(a - b) > 0.0005)
                    for a, b in zip(want, got)
                ):
                    discrepancies.append((cell, method, str(qnames[i]), want, got, expected_rank, position))
                examined += 1
    doc = {
        "eval_sha256": selection["eval_sha256"], "plan_lock_sha256": selection["plan_lock_sha256"],
        "sample_seed": 58, "sample_queries": len(chosen_idx), "checked_rows": examined,
        "discrepancies": discrepancies,
    }
    with (directory / "expansion_audit.json").open("x") as f:
        json.dump(doc, f, indent=2)
    print(f"Independently checked {examined} expansion and control rows across 16 conditions and heights.")
    print(f"Discrepancies: {len(discrepancies)}.")
    assert not discrepancies, discrepancies[:5]


if __name__ == "__main__":
    main()

