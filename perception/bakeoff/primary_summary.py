"""Summarize the four predeclared selection cells on test, with paired intervals."""

import csv
import gzip

import numpy as np

import bakeoff_v2 as evaluation
from market import attributes


def read_query_rows(path, cells):
    rows = {cell: [] for cell in cells}
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            cell = row["condition"] + "_" + row["height"]
            if cell in rows:
                rows[cell].append((row["query_id"], int(row["person_id"]),
                                   float(row["AP"]), float(row["rank1_hit"])))
    expected_names = [row[0] for row in rows[cells[0]]]
    for values in rows.values():
        assert len(values) == 3368 and [row[0] for row in values] == expected_names
    averaged = np.asarray([[row[2:] for row in rows[cell]] for cell in cells]).mean(0)
    pids = np.asarray([row[1] for row in rows[cells[0]]])
    return expected_names, pids, averaged


def main():
    selection = evaluation.authorized_test()
    attrs = attributes("test")
    cells = selection["validation_cells"]
    values = {}
    names = None
    for model in selection["candidates"]:
        path = evaluation.RESULTS / f"test_{model}_queries.csv.gz"
        ordered, pids, values[model] = read_query_rows(path, cells)
        assert names is None or ordered == names
        names = ordered
    best = selection["primary_model"]
    rows = {
        model: evaluation.summarize_reid(scores, pids, attrs,
                                         comparator=None if model == best else values[best])
        for model, scores in values.items()
    }
    doc = evaluation.base_doc(cells=cells, primary_model=best,
                              comparison_notes="Rows compare each model minus the validation winner.",
                              models=rows)
    evaluation.write_json(evaluation.RESULTS / "test_primary_summary.json", doc)


if __name__ == "__main__":
    main()

