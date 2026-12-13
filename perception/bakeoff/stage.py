"""Prepare an external bakeoff work directory from the frozen experiment files."""

import hashlib
import os
from pathlib import Path
import shutil


def main():
    work_dir = Path(os.environ.get("LAST_SEEN_WORK_DIR", "artifacts"))
    dest = work_dir / "bakeoff"

    for folder in ("code", "results/revision-1", "features/revision-1"):
        (dest / folder).mkdir(parents=True, exist_ok=True)

    for path in Path("perception/bakeoff").glob("*.py"):
        if path.name != "stage.py":
            shutil.copy2(path, dest / "code" / path.name)

    results = Path("results/bakeoff")
    for path in sorted(results.glob("PLAN*.md")):
        shutil.copy2(path, dest / path.name)
    for name in ("validation_ids.json", "reference_baseline.json", "weights.json"):
        shutil.copy2(results / name, dest / name)

    provenance = Path("perception/provenance/bakeoff")
    locks = [provenance / name for name in ("PLAN.lock", "PLAN.lock.revision-1", "PLAN.lock.colour-age")]
    for path in locks:
        shutil.copy2(path, dest / path.name)

    for lock in locks:
        for line in lock.read_text().splitlines():
            expected, _, name = line.partition("  ")
            if len(expected) != 64:
                continue
            actual = hashlib.sha256((dest / name).read_bytes()).hexdigest()
            if actual != expected:
                raise ValueError(f"Locked bakeoff file changed: {name}")

    print(f"Verified {len(locks)} bakeoff locks in {dest}")


if __name__ == "__main__":
    main()
