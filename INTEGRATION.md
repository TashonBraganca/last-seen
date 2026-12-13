# Last Seen integration

The search planner uses measured detection and recognition tables in both the local console and the scripted replay.

## Run the demo

1. Use Python 3.12 or later. From the repository root, install the search dependencies.

   ```sh
   python3 -m venv .venv
   . .venv/bin/activate
   python3 -m pip install -r requirements.txt
   ```

2. Start the console.

   ```sh
   python3 -m search.service --db ":memory:"
   ```

3. Open `http://127.0.0.1:8766`. Approve a camera query to see a simulated candidate.

Open `demo/index.html` directly for the offline replay. Run these commands to repeat the checks and refresh the replay.

```sh
python3 -m unittest discover -s tests
python3 -m eval.run_sweep --episodes 500
python3 -m eval.run_sweep --episodes 500 --teams 2
python3 -m demo.export
node tests/replay.cjs
node tests/console.cjs
```

## What connects

The planner reads `contracts/pod_table.json`, `lr_table.json` and `conformal.json`. The default uses zero-shot infrared detection and zero-shot re-identification. The optimistic alternatives are in the `*_optimistic` fields. The sweeps save JSON in `results/search/`.

The bridge reads an embedding from a frame card. It accepts 64 to 4,096 finite values in a nonzero vector. The 512-value CLIP-ReID projection fits. The included CLIP-ReID evaluator joins the projection with a 768-value feature. It returns 1,280 values. Use the same encoder output for the frame and the owner search.

Owner mode sends a signed `POST /query` to a separate loopback endpoint after operator approval. The packet and reply examples are in `contracts/`. Owner mode requires a non-placeholder frame card and a shared `LAST_SEEN_KEY`. The default console returns one fixed candidate from a stub. The operator selects `Confirm` to apply a candidate to the search.

## What the demo simulates

The 360 camera placements, recorder access, travel, contacts and alerts are synthetic. The map uses OpenStreetMap. Live footage, a perception endpoint and dispatch are outside the demo. The development sweeps measure simulated contact rates.

The perception scripts and A100 plans document the measurements. Active scripts use `artifacts/` unless you set `LAST_SEEN_WORK_DIR`. Run `python3 -m perception.bakeoff.stage` to prepare the locked bakeoff layout. The experiments require their original data, weights and software. The archived pod scripts retain their original paths.

Map data © OpenStreetMap contributors, extract dated 2026-12-12 21:21:21 UTC. [OpenStreetMap attribution](https://www.openstreetmap.org/copyright), [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/).
