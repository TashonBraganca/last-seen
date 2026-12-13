import json
from pathlib import Path

with open("/dev/shm/last-seen-hack/detect/work/results/llvip_splits.json") as f:
    s1 = json.load(f)

all_train = sorted(s1["train_fit"] + s1["train_val"])
test_files = list(s1["test"])

# Keep related train scenes {05, 06, 08, 09, 16} ALL in train_fit!
val_scenes = ["15", "17", "18", "25"]
train_fit = [fn for fn in all_train if fn[:2] not in val_scenes]
train_val = [fn for fn in all_train if fn[:2] in val_scenes]

fit_sc = sorted(set(fn[:2] for fn in train_fit))
val_sc = sorted(set(fn[:2] for fn in train_val))
test_sc = sorted(set(fn[:2] for fn in test_files))

assert set(["05", "06", "08", "09", "16"]).issubset(set(fit_sc)), "Related scenes must stay together in train_fit!"
assert len(set(fit_sc) & set(val_sc)) == 0
assert len(set(fit_sc) & set(test_sc)) == 0
assert len(set(val_sc) & set(test_sc)) == 0

out = {
    "train_fit": train_fit,
    "train_val": train_val,
    "test": test_files,
    "fit_scenes": fit_sc,
    "val_scenes": val_sc,
    "test_scenes": test_sc,
    "note": "Keeps visually related train scenes {05,06,08,09,16} on the same side (train_fit).",
}
with open("/dev/shm/last-seen-hack/detect/work/results/llvip_splits_v2.json", "w") as f:
    json.dump(out, f)
print(f"splits_v2: train_fit={len(train_fit)} ({fit_sc}), train_val={len(train_val)} ({val_sc}), test={len(test_files)} ({test_sc})")
