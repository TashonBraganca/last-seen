# Integration run log

Both search demos use the measured contracts. The development sweep triggered the switch to perception with either one or two field teams.

## Environment and commands

Run from the repository root. The final checks used Python 3.12.13, NumPy 2.5.5, Astral 3.2 and Node v26.12.1. The Python environment was outside the repository.

```sh
LAST_SEEN_CHECK_ENV=$(mktemp -d /tmp/last-seen-check.XXXXXX)
print -r -- "$LAST_SEEN_CHECK_ENV" > /tmp/last-seen-final-check-env.txt
/Users/tashonbraganca/.local/share/uv/python/cpython-3.12-macos-aarch64-none/bin/python3.12 -m venv "$LAST_SEEN_CHECK_ENV"
"$LAST_SEEN_CHECK_ENV/bin/python3" -m pip install -r requirements.txt
export PATH="$LAST_SEEN_CHECK_ENV/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
python3 --version
python3 -c 'import numpy, astral; print("NumPy", numpy.__version__, "| Astral", astral.__version__)'
node --version
```

```text
Successfully installed astral-3.2 numpy-2.5.5
Python 3.12.13
NumPy 2.5.5 | Astral 3.2
v26.12.1
```

## Search, demo and map checks

```sh
python3 -m unittest discover -s tests
python3 -m demo.export
node tests/replay.cjs
node tests/console.cjs
python3 -m search.overpass_import data/overpass.json && cmp data/corridor.json data/corridor-osm.json && rm data/corridor-osm.json && printf 'Map matches the committed-input candidate byte-for-byte.\n'
```

```text
Ran 18 tests in 4.868s
OK
23 steps exported
Replay state checks passed
Console render and review flow passed
14850 nodes 35418 directed edges 1172 zones
Map matches the committed-input candidate byte-for-byte.
```

The Node scripts used a mock DOM. The HTTP test suite included one expected 400 for an invalid command. A separate local HTTP check ran the service module against the test suite's stub owner.

<details>
<summary>Loopback command and fixture</summary>

```sh
cat > /tmp/last-seen-final-loopback.py <<'PY'
import json, os, subprocess, sys, tempfile, threading
from http.server import HTTPServer
from pathlib import Path
from urllib.request import Request, urlopen
sys.path[:0] = ['.', 'tests']
from test_service import Owner

with tempfile.TemporaryDirectory() as tmp, HTTPServer(('127.0.0.1', 0), Owner) as owner:
    card = json.loads(Path('contracts/frame_demo.json').read_text())
    card['placeholder'] = False
    frame = Path(tmp)/'fixture.json'
    frame.write_text(json.dumps(card))
    worker = threading.Thread(target=owner.serve_forever, daemon=True)
    worker.start()
    service = subprocess.Popen(
        [sys.executable, '-m', 'search.service', '--port', '0', '--db', ':memory:',
         '--frame', str(frame), '--owner-port', str(owner.server_port)],
        env=dict(os.environ, LAST_SEEN_KEY='integration-test'),
        stdout=subprocess.PIPE, text=True)
    try:
        base = service.stdout.readline().strip()
        assert base.startswith('http://127.0.0.1:')
        for route in ('/', '/replay'):
            with urlopen(base+route, timeout=10) as response:
                assert response.status == 200 and 'text/html' in response.headers['Content-Type']
                assert b'<!doctype html>' in response.read().lower()
        with urlopen(base+'/state', timeout=10) as response:
            assert response.status == 200
            state = json.load(response)
        idx = next(i for i, a in enumerate(state['actions']) if a['kind'] == 'owner_query')
        payload = json.dumps(dict(op='approve', index=idx, revision=state['revision'])).encode()
        request = Request(base+'/command', data=payload, headers={'Content-Type':'application/json'})
        with urlopen(request, timeout=10) as response:
            assert response.status == 200
            update = json.load(response)
        assert len(owner.packet['embedding']) == 512
        assert update['events'][-1]['kind'] == 'candidate'
        assert state['probabilities'] == update['probabilities']
        assert 'embedding' not in update['frame']
        print('Loopback: console, replay, state, command and stub owner query all returned HTTP 200.')
        print('Stub owner received 512 values. Candidate left probabilities unchanged until review.')
    finally:
        service.terminate()
        service.wait(timeout=10)
        owner.shutdown()
        worker.join(timeout=10)
PY
python3 /tmp/last-seen-final-loopback.py
```

```text
Loopback: console, replay, state, command and stub owner query all returned HTTP 200.
Stub owner received 512 values. Candidate left probabilities unchanged until review.
```

</details>

The first loopback check closed the replay response before it read the body. The server logged `BrokenPipeError: [Errno 32] Broken pipe`. Reading the full response removed that error.

## Development sweeps

The benchmark expected the planner to finish within 2 percentage points of B1 at 15:00. At 23:00 it expected a 10-point lead over B1 and a 3- to 8-point lead over B2. The switch rule fires if the lead over B2 at 23:00 with two reviewers is below 3 points.

```sh
/usr/bin/time -p python3 -m eval.run_sweep --episodes 100
/usr/bin/time -p python3 -m eval.run_sweep --episodes 500
/usr/bin/time -p python3 -m eval.run_sweep --episodes 500 --teams 2
```

The 100-episode timing check ran with the system Python and took 3.03 seconds. The saved 500-episode runs used the environment above.

```text
15:00 within 2 pp of B1. At 23:00 expect +10 pp vs B1 and +3 to +8 vs B2 at 120 min.
```

<details>
<summary>Exact output for the saved sweeps</summary>

```text
1380 2 ['large gain']
1380 1 ['large gain']
1380 4 ['large gain']
900 2 ['action orders', 'large gain']
900 1 ['action orders', 'large gain']
900 4 ['action orders', 'large gain']
1110 2 ['large gain']
1110 1 ['large gain']
1110 4 ['large gain']
real 5.45
user 4.47
sys 0.04
```

```text
1380 2 ['large gain']
1380 1 ['large gain']
1380 4 ['large gain']
900 2 ['large gain']
900 1 ['large gain']
900 4 ['large gain']
1110 2 ['large gain']
1110 1 ['large gain']
1110 4 ['large gain']
real 6.04
user 5.06
sys 0.04
```

</details>

| Field teams | B0 at 120 min | B1 at 120 min | B2 at 120 min | Ours at 120 min |
| --- | ---: | ---: | ---: | ---: |
| 1 | 6.6% | 25.6% | 27.8% | 27.8% |
| 2 | 7.4% | 36.2% | 36.2% | 36.2% |

These are the 23:00 cells with two reviewers. The paired gain over B2 was 0.0 points in both cells. The one-team sweep triggered three action-order warnings at 15:00. All 18 cells triggered the large-gain warning on the gap to B0. The held-out seeds were unused.

## Input and output checks

```sh
for file in pod_table lr_table conformal pod_table.detect pod_table.reid; do
  cmp "contracts/$file.json" "../last-seen/contracts/$file.json"
done
python3 -c 'from pathlib import Path; from search.planner import Tables; t=Tables(Path("contracts")); assert t.placeholder is False and not t.assumptions; print(t.placeholder, t.assumptions)'
```

All five comparisons matched. The planner printed `False []`. A camera-registry check first failed on exact float equality. Only the last digits of two distance-derived fields differed. All 360 cameras matched within a relative tolerance of `1e-14`, with exact node and zone matches.

```text
Five source contracts match byte-for-byte. Tables.placeholder=False. Zero fallback warnings.
The search bridge accepts the 512-value demo frame.
All 360 synthetic cameras match the generator within floating-point tolerance.
results/search/dev1.json: 9/9 measured dev cells, switch_to_perception=True
results/search/dev2.json: 9/9 measured dev cells, switch_to_perception=True
Both replay exports contain the same measured tables and one-team sweep.
```

## Perception checks

```sh
python3 - <<'PY'
from pathlib import Path
scripts = sorted(p for folder in ('search', 'demo', 'eval', 'tests', 'perception', 'a100')
                 for p in Path(folder).rglob('*.py'))
for path in scripts:
    compile(path.read_bytes(), str(path), 'exec')
print(f'All {len(scripts)} Python files compiled without writing bytecode.')
PY
LAST_SEEN_WORK_DIR=$(mktemp -d /tmp/last-seen-research.XXXXXX) python3 -m perception.bakeoff.stage
LAST_SEEN_AUDIT_DIR=$(mktemp -d /tmp/last-seen-bakeoff-audit.XXXXXX)
mkdir "$LAST_SEEN_AUDIT_DIR/input"
cp results/bakeoff/*.json "$LAST_SEEN_AUDIT_DIR/input/"
cp ../last-seen/results/bakeoff/*_queries.csv.gz "$LAST_SEEN_AUDIT_DIR/input/"
/usr/bin/time -p python3 perception/bakeoff/export_tables_v2.py "$LAST_SEEN_AUDIT_DIR/input" "$LAST_SEEN_AUDIT_DIR/output"
for file in results/bakeoff/tables_v2/*.csv; do
  cmp "$file" "$LAST_SEEN_AUDIT_DIR/output/${file##*/}"
done
```

```text
Verified 3 bakeoff locks in /tmp/last-seen-research.nCTN6Q/bakeoff
"gate_passed": true,
real 1.05
All five exported bakeoff CSVs match shipped results byte-for-byte.
All 85 Python files compiled without writing bytecode.
```

The first compile found a syntax error in the original LLVIP inspection script. The next revision had unquoted dictionary keys. The copy retains the third revision, which fixes both errors. GPU runs and a live perception endpoint remain untested here.

## What was left out

- The teammate's two placeholder sweeps, three old handoff documents and byte-identical `data/corridor-osm.json` copy. The live graph is `data/corridor.json`.
- The source virtual environment, Python caches, local logs, weights, datasets and credentials. The copy includes 3 plots. It leaves out 12 images of crops or frames with boxes.
- Raw per-query result arrays and archives. This includes 44 NPZ files and 9 compressed CSVs. The small result tables are included.
- `a100/detect_pull/scripts/inspect_llvip.py` and `inspect_llvip_v2.py`. The `inspect_llvip_v3.py` copy remains. Frozen detection and re-identification code is in `a100/detect_pull/` and `perception/provenance/reid/pod_code/`.

`docs/` is empty in the working folder. The owner can add the submission report there.

## Clean checkout check

A temporary copy of the staged files reproduced both sweep files and both replay exports byte-for-byte. Git preserves the bytes in copied files so a checkout cannot change contract or lock hashes through line-ending conversion.

```sh
git diff --cached --check
LAST_SEEN_INDEX_DIR=$(mktemp -d /tmp/last-seen-index.XXXXXX)
git checkout-index --all --prefix="$LAST_SEEN_INDEX_DIR/"
cd "$LAST_SEEN_INDEX_DIR"
shasum -a 256 results/search/dev1.json results/search/dev2.json demo/index.html demo/scenario.json > before.sha
python3 -m unittest discover -s tests > unittest.log 2>&1 && tail -4 unittest.log
python3 -m eval.run_sweep --episodes 500 > sweep1.log && tail -1 sweep1.log
python3 -m eval.run_sweep --episodes 500 --teams 2 > sweep2.log && tail -1 sweep2.log
python3 -m demo.export && node tests/replay.cjs && node tests/console.cjs
shasum -a 256 -c before.sha
```

```text
Ran 18 tests in 4.207s
OK
1110 4 ['large gain']
1110 4 ['large gain']
23 steps exported
Replay state checks passed
Console render and review flow passed
results/search/dev1.json: OK
results/search/dev2.json: OK
demo/index.html: OK
demo/scenario.json: OK
```
