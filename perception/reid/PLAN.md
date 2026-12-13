# Re-ID plan (P3, P4, P5): locked before any A/B training

Written 2026-12-12 ~21:35 UTC (2026-12-13 03:05 IST). Pod paths: code and data in /dev/shm/last-seen-hack/reid/
(the /workspace quota is full; small files get copied to /workspace/last-seen-hack/reid/ when there is room).

## What already ran before this lock (allowed, disclosed)
- Baseline eval of the untouched MSMT17 checkpoint (`base_msmt17`) on all P3 cells. Clean 128 px: rank-1 75.33, mAP 50.28.
- Preflight on TRAIN data only: step-0 ID loss 6.483 vs log(651)=6.479; params change after step 1; overfit one batch
  (triplet to ~0, ID loss falling); one real epoch of arm B, seed 1: 160 steps, 33 s, peak 5.4 GB, val mAP 71.0 -> 89.2.
  A sampler bug (40-step epochs) was found and fixed in preflight. No fine-tuned checkpoint has been scored on query/gallery.

## Data and splits
- Market-1501 (sha256 416bb77b...fe96, 152,733,771 bytes). Train 12,936 imgs / 751 IDs; query 3,368 / 750 IDs;
  gallery 19,732, of which 3,819 junk (pid -1, dropped) and 2,798 distractors (pid 0, kept) -> 15,913 scored.
- Train IDs ∩ test IDs = 0; md5(train images) ∩ md5(query+gallery images) = 0 (data_report.json).
- Validation: 100 of the 751 train IDs, numpy RandomState(0) (train_val_split.json). Fit on the other 651 IDs (11,342 imgs).
- P5 halves: the 750 test query IDs split in two by RandomState(0), saved to p5_id_halves.json BEFORE any fitting.

## Start point
MSMT17_clipreid_ViT-B-16_60.pth only (sha256 9974ef57...1c63). 162 image-branch keys matched, 0 missing; only the
text branch, prompt learner and the 1041-class MSMT classifier are unused. No Market checkpoint is downloaded or used.

## Evaluator (frozen; hashes in PLAN.lock)
eval_reid.py + common.py. Query = clean native crop. Gallery = condition x height. Standard Market protocol
(junk dropped, distractors kept, same pid+same camera dropped). Feature = cat(CLS 768, projected CLS 512) before BN, L2-normalised,
cosine. Per-query AP and rank-1 hit saved for every cell. Noise is seeded by (condition, height, batch index) with a fixed
batch of 256, so every model sees identical gallery pixels.

Conditions (common.py), applied after area-downsampling to height h (then bilinear to 256x128):
- dim: blur sigma 0.7 px; x' = 0.45 * x^2.0; noise sigma = sqrt(0.015^2 + 0.04^2 * x'); 8-bit quantise.
- dim_strong (night_colour): blur 0.9; x' = 0.20 * x^2.0; read 0.02, shot 0.05; 8-bit.
- gray (proxy): luma 0.299R+0.587G+0.114B to 3 channels.
- nir_proxy (proxy): red channel to 3 channels (Ye et al. ICCV 2021 channel idea; NIR is closest to red).
- dim_gray, dim_nir: dim, then gray / red channel.
Heights: 24, 32, 48, 64, 96, 128 px (128 = native Market crop).

## Run matrix (P4)
| arm | seeds | epochs | difference |
|---|---|---|---|
| A | 1, 2 | 20 | standard aug only |
| B | 1, 2 | 20 | + night aug on a random half of each batch |

Identical for A and B: Adam, backbone LR 5e-6, heads (BN necks + new 651-way classifiers) LR 5e-5, weight decay 1e-4,
1-epoch linear warmup then cosine to 1% ; batch 64 = 16 IDs x 4 imgs (RandomIdentitySampler); bf16 autocast; full fine-tune
of the image encoder; loss = 0.25 * (CE-label-smooth-0.1 on both heads) + 1.0 * (batch-hard triplet margin 0.3 on CLS and proj CLS);
standard aug flip 0.5, pad 10 + crop, random erasing 0.5. Separate RNG streams so A and B with the same seed see the same batches
and the same standard-aug draws. GPU cap 9.0/46 of the L40S.

Night aug for B (frozen): with p=0.5 per image, one of {dim, dim_strong, gray, random single channel R/G/B, dim+gray,
dim+random channel}, uniformly, using the same parameters as the test conditions, applied at native 128 px (no resolution aug,
so the arms differ only in light/colour). Disclosed bias: B trains on the same transform family it is tested on, which favours B;
the red channel equals nir_proxy exactly.

Scored checkpoint: the FINAL epoch of each run (no selection). Validation mAP is logged only as a health check.
Second stage of CLIP-ReID (text prompt learning) is skipped.

## Analysis
- Delta mAP (B - A) per cell, per-query AP averaged over the two seeds within each arm, paired by query.
  95% CI: bootstrap over query identities (resample the 750 IDs, 2,000 reps, seed 0).
- Seed spread: B - A per seed reported too.
- Primary decision cell: mean of dim_gray_48 and dim_gray_64.
- Secondary: age slice using Market-1501 attribute labels (young / teenager / adult / old), n per class reported; no interval if
  under 20 query IDs.

## Expected before running
- A vs base: large gain on clean (in-domain adaptation; I expect clean mAP 50 -> 75-85). Not an alarm: domain shift, not leakage.
- B vs A: +3 or more mAP on dim_gray at 48-64 px; my own guess is +5 to +12 on gray/nir/dim_gray cells; clean within 1 point.
- Rank-1 at 48 px dim_gray under half of clean full-size (base: clean_128 75.3).

## Decision rule (kill rule)
Adopt B if, on the primary cell, Delta mAP >= 2.0 AND its 95% CI excludes 0 AND clean_128 Delta mAP >= -1.0.
Otherwise keep A, and report the null. The P5 model is seed 1 of the adopted arm.

## Alarms (stop and hunt a bug)
B - A > 15 mAP anywhere; A and B identical per-query; mAP constant across conditions; conditions not changing luminance;
cross-domain clean mAP of the base > 85.

## P5 (calibration)
Cells: regime x height bin. Regime map: day = clean, dusk = dim, night_colour = dim_strong,
infrared = best available honest source (LLVIP visible->thermal t+k if built and trustworthy; else dim_nir proxy), named in "source".
Height bin map (contract bins [0,32,48,64,96,128,inf]): measured at the bin's lower edge, 24 px for the first bin (conservative).
Genuine = same ID, different camera. Impostor = 200 random other-ID gallery images per query.
LR = smoothed genuine / impostor histogram density, fit on half 1 of query IDs, clipped [1/20, 20]; infrared capped [1/3, 3].
Reliability on half 2. Split-conformal (alpha 0.1): threshold = calibrated quantile of each query's best genuine score on half 1;
report coverage and mean list size on half 2 (list = gallery items scoring >= threshold, out of ~15.9k).
p_recognise = rank-1 per cell (proxy for "a reviewer recognises the child"), n and bootstrap CI.

## Secondary (time permitting, runs after A/B are launched)
- LLVIP visible->thermal matching on LLVIP TEST: same-instant (optimistic upper bound) and pseudo-track t+k. Thermal (LWIR), not NIR.
- AGW SYSU-MM01 checkpoint (25 min time box), zero-shot on the same tests.

## Revision 1, 2026-12-12T21:25:32Z, before any cross-modality result exists
- LLVIP pseudo-tracks: consecutive LLVIP file indices are far apart in time, so IoU linking gives mostly length-1 tracks
  (7,935 tracks from 8,302 test boxes; 216 usable k=1 pairs, median shift 0.34 box widths; no pairs at k>=5).
  So the "different moment" test uses k=1 (next frame index). Same-instant test = optimistic upper bound.
- Gallery per query = positive + thermal crops of other people in the positive frame + all usable thermal crops from other
  LLVIP test scenes. Same-scene crops from other frames are excluded because the same person recurs unlinked.
- Boxes >= 80 px tall and not truncated. CIs: bootstrap over queries, and over scenes (7 test scenes, so the scene CI is coarse).
- AGW (SYSU-MM01, ckpt sysu_awg_p4_n8_lr_0.1_seed_0.t, Google Drive) zero-shot: query visible stem, thermal/proxy-IR gallery
  through the thermal stem. Market cells for AGW use eval_xmodal.py, whose Market code is cross-checked against eval_reid.py
  on CLIP-ReID base cells (must reproduce to 0.1).
- Models on LLVIP: base MSMT17, A_s1, B_s1 (and seed 2 if time), AGW.
- Expected: CLIP-ReID same-instant rank-1 30-60%; t+1 lower; AGW somewhat better on thermal than CLIP-ReID base;
  B >= A on LLVIP by a few points (channel/gray aug), uncertain.

## Revision 2, 2026-12-12T21:29:46Z, before any fine-tuned model has a test or LLVIP number
- GPU cap is now 7.5 GB total, so all GPU jobs run one at a time (train peak 6.5 GB reserved). The frozen common.py still sets a
  9.0/46 per-process fraction; that is not binding (no single job exceeds 6.5 GB) and is left as is to keep the hash.
  Killed partial runs are logged in logs/RUNS.md.
- LLVIP t+1 test DROPPED before any score: a 10-pair montage (results/llvip_k1_montage.png) shows about 4 of 10 IoU-linked
  pairs are different people, because LLVIP frames are far apart in time. Only the same-instant test is run, reported as an
  optimistic upper bound. Bootstrap by sequence (first two filename digits) and by query.
- P5 model selection (owner rule, replaces "seed 1 of the adopted arm"): the calibration tables use whichever model is best on
  Market-TRAIN validation IDs (100 held-out IDs) at 05:45 IST among CLIP-ReID A, CLIP-ReID B and the bake-off agent's
  validation-chosen model if it exists by then. Never chosen on test. Validation score = mean mAP over the 7 conditions x
  heights {32, 64, 128} on the validation IDs (val_select.py; query = first image per (id, camera), rest gallery,
  same id + same camera dropped). A validation score on clean images alone would never favour a night model, so night
  conditions are included. Candidates: A_s1, A_s2, B_s1, B_s2 (base for reference). The A/B kill rule on test is still
  reported as the ablation result; it no longer picks the P5 model.

## Revision 3, 2026-12-12T22:14:00Z, AFTER seeing seed-1 test results (post-hoc, labelled as such)
- Alarm fired: seed-1 B - A exceeds 15 mAP on many night cells (max +45.6 on dim_gray_128; dim_gray_48/64: +18.7/+35.2).
  Clean: -1.0 at 128 px, -6.0 at 24 px.
- Bug hunt, done: training script never reads test data; night_frac 0.50 in B and 0.0 in A every epoch; gallery luminance
  identical to 5 decimals across base/A/B for the same cell (same pixels); checkpoints differ; eval_reid.py and common.py hashes
  unchanged. No mechanical bug found.
- Leading explanation: train/test transform match. B trained on the exact parametric family it is scored on.
- Check (post-hoc, eval_heldout.py): three night-like corruptions B never saw: sodium (linear darkening 0.30, orange cast,
  motion blur, flat noise), ir_illum (mean of G and B channels, contrast halved, blur 1.2, noise), dim_gain (gamma 2.4 gain 0.25,
  noise, 8-bit, then x3 digital gain). Heights 48, 64, 128. Models: base, A_s1, A_s2, B_s1, B_s2.
- Expected: B still beats A on held-out corruptions but by much less than on matched ones (guess +5 to +15 mAP).
- Interpretation rule, fixed now: if mean B - A over held-out cells at 48-64 px is under 3 mAP, the headline is
  "B learned our synthetic transforms, not night"; the matched-cell gain is reported only as an upper bound. If it is 3 or more
  with CI excluding 0, report both, with the held-out number as the more honest estimate of a real-night gain.
- The pre-registered kill rule (on the matched dim_gray cells) is still computed and reported as written.

## Revision 4, 2026-12-12T22:58:39Z
- AGW run crashed at import (its model.py collides with CLIP-ReID model package) before any number. eval_xmodal_v2.py = eval_xmodal.py with only the import changed to load AGW model.py by file path. Used for AGW only.

## Revision 5, 2026-12-12T23:15:44Z
- AGW v2 run failed at torch.load (PyTorch 2.6 weights_only rejects numpy globals) before any number. eval_xmodal_v3.py = v2 + weights_only load with an explicit numpy allowlist (no weights_only=False). AGW only.
