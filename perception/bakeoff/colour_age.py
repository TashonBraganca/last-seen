"""Slice the pre-registered clothing-colour grid by the published age labels."""

import argparse
import time

import numpy as np
import torch
from torch.nn import functional as F

import bakeoff_v2 as evaluation
from market import AGES, LOWER, UPPER, ROOT, attributes, split_test
from metrics import summarize_values

LOCK = ROOT / "PLAN.lock.colour-age"


def age_stats(truth, predicted, confidence, gallery_pids, ages, palette):
    known = truth >= 0
    correct = predicted == truth
    confident_wrong = (confidence > 0.5) & ~correct
    scores = np.column_stack((correct, confident_wrong)).astype(float)
    output = {}
    for number, name in ((-1, "all"), *AGES):
        subset = known if number == -1 else known & (ages == number)
        values = summarize_values(scores[subset], gallery_pids[subset], ("accuracy", "confident_wrong"))
        counts = np.bincount(truth[subset], minlength=len(palette))
        right = np.bincount(truth[subset & correct], minlength=len(palette))
        populated = counts > 0
        values["mean_per_colour_accuracy"] = float(100 * np.mean(right[populated] / counts[populated])) if populated.any() else None
        values["majority_baseline"] = float(100 * counts.max() / counts.sum()) if counts.sum() else None
        values["label_counts"] = dict(zip(palette, counts.tolist()))
        output[name] = values
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=evaluation.COLOUR_NAMES)
    args = parser.parse_args()
    for line in LOCK.read_text().splitlines():
        expected, sep, name = line.partition("  ")
        if sep and len(expected) == 64:
            assert evaluation.digest(ROOT / name) == expected
    evaluation.authorized_test()
    evaluation.check_storage()
    torch.cuda.set_per_process_memory_fraction(1.5 / 46.0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    doc = evaluation.read_json(evaluation.RESULTS / f"test_colour_{args.name}.json")
    _, gallery = split_test()
    attrs = attributes("test")
    mask = np.asarray([pid in attrs for pid in gallery.pid])
    labels = np.asarray([attrs[pid] for pid in gallery.pid[mask]])
    pixels = {}
    result = evaluation.base_doc(model=args.name, cells={}, pixel_stats=pixels,
                                 supplemental_eval_sha256=evaluation.digest(__file__),
                                 supplemental_plan_sha256=evaluation.digest(ROOT / "PLAN.colour-age.md"),
                                 supplemental_lock_sha256=evaluation.digest(LOCK))
    enc = evaluation.load_colour(args.name, doc["prompts"])
    evaluation.check_weights(args.name, enc)
    result["load"] = enc.load_info
    for condition, height in evaluation.CELLS:
        start = time.monotonic()
        cell = f"{condition}_{height}"
        features, _, info = evaluation.gallery_extract(enc, gallery, condition, height, logits=True)
        evaluation.check_views(cell, info, pixels)
        scored = features[torch.from_numpy(mask)]
        result["cells"][cell] = sides = {}
        for index, side, palette, prompt_slice in (
            (1, "upper", UPPER, slice(None, len(UPPER))),
            (2, "lower", LOWER, slice(len(UPPER), None)),
        ):
            confidence, predicted = F.softmax(scored[:, prompt_slice], dim=1).max(1)
            sides[side] = age_stats(labels[:, index], predicted.numpy(), confidence.numpy(),
                                    gallery.pid[mask], labels[:, 0], palette)
            for metric in ("accuracy", "confident_wrong"):
                assert abs(sides[side]["all"][metric] - doc["cells"][cell][side][metric]) <= 0.0001
        print(args.name, cell, "age slices checked against aggregate", round(time.monotonic() - start, 1),
              "seconds", "peak GPU bytes", torch.cuda.max_memory_allocated(), flush=True)
    result["peak_gpu_bytes"] = torch.cuda.max_memory_allocated()
    evaluation.write_json(evaluation.RESULTS / f"test_colour_age_{args.name}.json", result)


if __name__ == "__main__":
    main()

