# Last Seen

Last Seen is a search-planning prototype for a missing-child case that runs from daylight into night. It is tested with 360 simulated cameras along the Diva to Badlapur rail corridor. It keeps a probability map over the child's possible routes on a real street and rail map (Diva to Badlapur, Thane). It updates that map with evidence weighted by the light at each camera and the child's size in pixels. Then it ranks the next actions for a human to approve.

The central finding: at night, footage that does not show the child says almost nothing. On real street footage, a person 48 to 64 px tall in a street-lit colour frame is detected 16% of the time. In separate tests on darkened daylight crops, matching at that size works 5% of the time. A search that treats a night-time "not seen" like a daytime one removes 57% of a route's weight per miss, when the evidence supports under 1%.

Built for the Global AI and Robotics Hackathon 2026 (AI/ML domain). Read the report: [docs/REPORT.md](docs/REPORT.md), or the PDF [docs/Last_Seen_Solution_Report.pdf](docs/Last_Seen_Solution_Report.pdf). Every number in detail: [docs/REPORT_technical.md](docs/REPORT_technical.md). Demo video: https://youtu.be/r_ZHEGhn680

![Colour and thermal views of one LLVIP test camera, detections in green and misses in red](docs/media/frame_night.png)

Demo video: [docs/media/last_seen_night_scene.mp4](docs/media/last_seen_night_scene.mp4). One LLVIP test camera at night, one continuous shot of 319 frames, colour on the left and thermal on the right. RF-DETR Large (COCO weights, no fine-tuning) runs live on both views, about 36 ms per pair on one L40S. The video plays 2 frames a second so every box can be checked by eye. Green boxes are detections; red boxes are labelled people the model missed. On this shot it finds 72% of people on colour and 71% on thermal. Scripts: `demo/scene_detect_demo.py`, `demo/realtime_detect_demo.py`.

## Run it

Python 3.12 or later. No GPU, map download or credentials are needed.

```sh
python3 -m venv .venv && . .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m search.service --db ":memory:"     # console at http://127.0.0.1:8766
```

Open `demo/index.html` directly for the offline replay.

Checks:

```sh
python3 -m unittest discover -s tests          # 18 tests
python3 -m eval.run_sweep --episodes 500       # one field team, about 6 s
python3 -m eval.run_sweep --episodes 500 --teams 2
node tests/replay.cjs && node tests/console.cjs
```

[RUN_LOG.md](RUN_LOG.md) lists every command we ran for this commit and its output. [INTEGRATION.md](INTEGRATION.md) explains how perception connects to the planner.

## What is in the repository

| Folder | Contents |
|---|---|
| `search/` | Corridor graph, camera registry, day/night city clock, belief over route samples, planner, evidence log, owner query bridge, local console server |
| `contracts/` | The measured tables the planner reads: `pod_table.json` (detection and recognition by light and pixel height), `lr_table.json` (likelihood ratios), `conformal.json` (review-list sizes) |
| `perception/` | Detection, re-identification, model comparison and query experiment code |
| `results/` | Locked plans, per-item outputs and summaries for every perception experiment, plus the planner sweeps in `results/search/` |
| `eval/` | Planner sweep against three baselines |
| `demo/` | Offline replay of one night-time scenario |
| `data/` | OpenStreetMap corridor extract and the simulated camera registry |
| `tests/` | Python unit tests and two browser state tests |

## Main results

All perception numbers come from locked plans, frozen evaluators and held-out test sets. Intervals are bootstrap 95% intervals over test sequences or test identities.

| Question | Result |
|---|---|
| Does night hurt detection? | Colour-camera recall falls from 0.913 by day to 0.729 at night on the same camera (LLVIP sequence 26) |
| Are small people found? | Under 64 px tall, 8% on colour and 7% on infrared (LLVIP); 14% at 48 to 64 px on KAIST thermal |
| Does fine-tuning on infrared help? | On LLVIP, AP50 rises from 0.834 to 0.963 to 0.972 (3 seeds). On KAIST it falls from 0.511 to 0.28 to 0.32, so the planner uses the original model |
| Can a daytime photo be matched at night? | On real thermal pairs (LLVIP, 5,262 pairs), top-1 accuracy is 0.08% to 1.31% for every model we tried |
| Best off-the-shelf matcher | SOLIDER: 22.65 mAP on the night stand-in cells against 9.39 for CLIP-ReID (Market-1501, 750 unseen identities) |
| How does the planner compare with a careful dispatcher? | It matches it. The best development cell is +2.4 points [+0.8, +4.0] at dusk with two teams, under our 3-point bar. The held-out night cells tie, for a traced reason (report section 7) |

The night matching tests on Market-1501 use greyscale and dimmed daylight images as stand-ins for infrared. The cameras, owners and movement in the planner simulation are synthetic. [docs/REPORT.md](docs/REPORT.md) covers these limits in full.

## Data, models and licences

Datasets: LLVIP, KAIST Multispectral Pedestrian (test set), Market-1501, MSMT17. Models: RF-DETR (Apache 2.0), CLIP-ReID, SOLIDER, PersonViT, TransReID-SSL, AGW, SigLIP 2. None of the datasets or weights are included; the perception scripts record where each came from. The experiment scripts keep the paths of the GPU machines they ran on.

Map data © OpenStreetMap contributors, available under the [Open Database License](https://opendatacommons.org/licenses/odbl/1-0/).

## Team

Tashon Braganca (perception and measurement) and Prajwal (search, planner and console).
