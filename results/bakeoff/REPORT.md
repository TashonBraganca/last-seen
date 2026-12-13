# Last Seen Re-ID Bake-Off, Techniques, and Clothing-Colour Report

Date: 13 December 2026 (completed 04:35 IST). Evaluator SHA-256: `3a0f96b5e45664438e0617b7e23d31d9a1e4552c0d6482855bb39c199851ecda`. Plan lock (Revision 1) SHA-256: `74f7e29fb19704eac83965a378d0cb2f8ceb4b638fe1d429127db60d92445dcb`.

## Answer first

- **Winner (chosen on validation, before any test scoring):** SOLIDER Swin-Small (MSMT17 checkpoint). It led validation at 41.93 mAP on the four selection cells (`gray_48`, `gray_64`, `dim_gray_48`, `dim_gray_64`) and won all 20 unseen Market-1501 test cells (n = 3,368 queries, 750 identities, 15,913 gallery crops after removing 3,819 junk crops).
- **Primary night test score (mean across `gray_48`, `gray_64`, `dim_gray_48`, `dim_gray_64`):** SOLIDER reached **22.65 [21.52, 23.85] mAP** and **42.61 [40.73, 44.40]% rank-1**. It beat CLIP-ReID ViT-B/16 by **+13.26 [+12.41, +14.10] mAP** and **+22.02 [+20.32, +23.62] rank-1 points**. It beat runner-up PersonViT ViT-S/16 by **+9.20 [+8.47, +9.94] mAP** and **+15.89 [+14.38, +17.36] rank-1 points**.
- **Day versus harsh simulated night:** On `clean_128`, SOLIDER scored **71.22 [69.66, 72.85] mAP** and **89.37 [88.09, 90.58]% rank-1** (CLIP-ReID: 50.30 [48.64, 52.06] mAP, 75.48 [73.72, 77.23]% rank-1). On `dim_gray_48`, SOLIDER fell to **7.63 [6.93, 8.39] mAP** and **19.12 [17.06, 21.21]% rank-1** (CLIP-ReID: 2.40 [2.07, 2.81] mAP, 5.58 [4.54, 6.74]% rank-1). Rank-1 at 48 px darkened grayscale dropped below one-quarter of clean 128 px.
- **Re-ID techniques on SOLIDER:** Confirmed-sighting query expansion (oracle top-20 confirmation, weight 0.75) produced the largest gains, and most of the gain survived when the entire confirming camera was excluded (`dim_gray_64`: +11.35 [+10.65, +12.10] mAP overall and +7.70 [+7.03, +8.42] mAP on unseen cameras; `dim_gray_48`: +6.68 [+6.10, +7.28] mAP overall and +4.14 [+3.62, +4.68] mAP on unseen cameras). Flip TTA and multi-query pooling gave small steady gains. k-reciprocal re-ranking helped strongly on cleaner or larger views (+16.94 mAP on `gray_64`) but faded in severe darkened grayscale (+0.93 mAP on `dim_gray_48`). Equal-weight ensembling with PersonViT hurt every cell (-11.44 [-12.45, -10.49] mAP on `dim_gray_64`) because PersonViT broke down under gamma darkening.
- **Clothing colour fades and hallucinates at night:** Zero-shot upper-body colour accuracy stayed well above 12.5% uniform chance on `clean_128` and `dim_128` (SigLIP 2 Base: 69.58% and 58.61%; CLIP ViT-B/16: 49.84% and 50.68%). Under `gray` and `nir_proxy`, mean per-colour accuracy dropped to 18.9% to 29.1%. Under `dim_gray` at 32 to 64 px, mean per-colour accuracy collapsed to 12.5% to 13.6% (pure chance, predicting black) while confident wrong predictions (softmax > 0.5) surged to 69.3% to 85.2%. Lower-body zero-shot prompting on full crops was weak even on `clean_128` (27.22% CLIP, 22.61% SigLIP 2) and collapsed to 12.50% macro accuracy under `dim_gray`.
- **Children subset:** Market-1501 test contains only 9 queries from 2 visually labelled `young` identities (30 gallery crops in the colour test). This is too small for any confidence interval, and the labels are visual annotations on campus pedestrians rather than verified child CCTV.
- **Main caveats:** All night and infrared cells are visible-light proxies (`gray`, replicated red channel `nir_proxy`, and gamma-darkened `dim` / `dim_gray`), not real 850 nm infrared CCTV. Confirmed-sighting expansion uses oracle top-20 ground truth rather than a human reviewer. Public pretraining corpora (LUPerson and web image-text data) were not audited for Market-1501 image overlap.

## 1. Model research screen

Four MSMT17-trained RGB re-ID models were loaded for the bake-off. Market-1501 stayed completely unseen during training. Published numbers below are reported as `mAP / rank-1` and reflect each paper's own benchmark protocol.

| Model and venue | Weights and training data | Best evidence for this task | Strongest evidence against using it | Loaded tonight |
|---|---|---|---|---|
| CLIP-ReID (AAAI 2023) | Official ViT-B/16 on pod; OpenAI CLIP web pretraining, then MSMT17 train | 2026 cross-domain study (arXiv 2601.20598) reports 50.59 mAP on Market from MSMT17 | Same study drops to 16.32 mAP on LaST and 7.93 on CelebReID under domain shift | Yes (baseline) |
| SOLIDER (CVPR 2023) | Official Swin-Small MSMT17 checkpoint (Google Drive); LUPerson self-supervised pretraining, then MSMT17 | SapiensID reports 73.20 / 89.85 on Market with SOLIDER Swin-Base from MSMT17 | Published transfer uses Swin-Base; WebBody pose/scale benchmark falls to 1.98 mAP | Yes (winner) |
| PersonViT (Aug 2024 preprint) | Third-party HF export (`maennyn/personvit-reid-msmt17-vit-s`) of author MSMT17 ViT-S/16; LUPerson MIM pretraining | 2026 comparison (Springer) reports 80.1 / 92.5 for ViT-B from MSMT17 to Market | Published number uses larger ViT-B; our test found severe collapse under gamma darkening | Yes (runner-up) |
| TransReID-SSL (CVPR 2022) | Official ViT-S/16 + ICS stem (Google Drive); LUPerson DINO/ICS pretraining, then MSMT17 | Released checkpoint reproduces 68.3 / 86.2 on MSMT17 test set | Repo transfer results use target adaptation; in-domain MSMT17 does not prove Market transfer | Yes |
| PLIP (NeurIPS 2024) | Drive/Baidu checkpoints; SYNTH-PEDES person images with generated text | Strong cross-domain text-to-image gains (+22.4 and +31.9 rank-1 over LGUR) | Headline RGB Market score (92.6 / 97.1) uses supervised Market fine-tuning | No |
| CION / ReIDZoo (NeurIPS 2024) | Drive checkpoints; pretraining on CION-AL clusters from LUPerson-NL video crops | 62.7 / 84.3 on Market-to-MSMT17 with ResNet50-IBN | Published transfer uses target adaptation; strongest Market figures train on Market | No |
| SapiensID (CVPR 2025) | Author-linked ViT-Base pretrained on WebBody4M | 68.26 / 88.18 on Market and 77.82 / 92.57 on CCVID without dataset fine-tuning | 384 px pose-guided pipeline needs body keypoints, untested on 32 to 64 px night crops | No |
| Instruct-ReID (CVPR 2024) | Author code and model links; trained on OmniReID (includes Market) | +4.3 mAP on LLCM and +0.5 mAP on Market over paper baselines | Training set includes Market-1501 (violates unseen-target rule) | No (excluded) |
| ReID5o (NeurIPS 2025) | Corrected weights on Baidu (Jan 2026); ORBench from SYSU-MM01 and LLCM | Corrected NIR-only run reports 48.79 / 57.55 on ORBench | Baidu-hosted weights; ORBench drops very poor captures and queries IR-to-RGB | No |
| DEEN (CVPR 2023) | Official LLCM code; no verified official checkpoint link (third-party variants exist) | 71.80 / 74.70 on SYSU-MM01 all-search, ahead of CAJ | Supervised infrared training and in-domain IR benchmark; no real IR test set tonight | No |
| CAJ (ICCV 2021) | Official SYSU-MM01 checkpoint on Drive; ImageNet init + visible/IR training | 66.89 / 69.88 on SYSU-MM01 all-search with compact two-stream ResNet | Trails DEEN by 4.91 mAP on SYSU-MM01; no real IR identity benchmark available tonight | No |
| TVI-LFM (NeurIPS 2024) | Author base and trained checkpoints; supervised SYSU-MM01, RegDB, LLCM + captions | 81.47 / 84.90 on Tri-SYSU all-search; 65.08 / 58.19 on Tri-LLCM | Headline requires generated captions in-domain; image-only backbone scores 66.74 mAP | No |

Four additional 2026 papers were reviewed and excluded because no public checkpoint link was found: AATransID (2026, reports 84.9 / 94.1 MSMT17-to-Market), ReText (Feb 2026 preprint, reports 84.7 / 93.9 using merged MSMT17 + single-camera data), SapiensID 2.0 (Aug 2026 preprint, human-trait distillation), and Granular Semantic Cognition (ECCV 2026 accepted paper list, text-assisted visible/IR).

## 2. Validation selection and reproducibility gate

Model and hyperparameter selection ran strictly on 100 held-out Market-1501 train identities (`validation_ids.json`, matching the re-ID training agent's frozen split, `RandomState(0)`). That split produced 357 queries (99 identities with cross-camera matches) and 789 gallery crops, with 0 identity overlap and 0 MD5 image overlap against Market-1501 test (verified in `data_report.json`). Selection was locked in `selection.json` before any test image was scored.

### Validation scores (mAP, n = 357 queries, 99 IDs, 789 gallery crops)

| Model | Selection mean (4 night cells) | `gray_48` | `gray_64` | `dim_gray_48` | `dim_gray_64` | `clean_128` (context) | Selected role |
|---|---:|---:|---:|---:|---:|---:|---|
| SOLIDER Swin-Small | 41.93 | 51.85 | 60.59 | 24.25 | 31.02 | 85.89 | Primary model |
| PersonViT ViT-S/16 | 27.23 | 45.60 | 51.41 | 5.57 | 6.33 | 81.18 | Runner-up (ensemble) |
| TransReID-SSL ViT-S/16 | 23.96 | 30.67 | 35.24 | 12.86 | 17.08 | 73.63 | Evaluated on test |
| CLIP-ReID ViT-B/16 | 23.68 | 28.99 | 37.55 | 11.65 | 16.53 | 71.57 | Baseline |

Selected technique hyperparameters on SOLIDER Swin-Small validation (same four cells):
- **k-reciprocal re-ranking:** `k1 = 20`, `k2 = 6`, `original_weight = 0.6` (validation mean 48.92 mAP; alternatives: `(20, 6, 0.3)` = 48.60, `(30, 6, 0.6)` = 48.41, `(30, 6, 0.3)` = 47.60).
- **Confirmed-sighting expansion:** `top_k = 20`, `confirmed_weight = 0.75` (validation mean confirmed-only gain +21.30 mAP; alternatives: `0.5` = +16.93, `0.25` = +9.03).

### Independent CLIP-ReID reproducibility gate

Before releasing any test grid, our independent evaluator ran CLIP-ReID on `clean_128` using the re-ID lane's copied transform code (`reference_common.py`, SHA-256 `0a3eba50c66659874e78762ca495ae47b20ed42f42d987538a3a7e50ad78bb7e`) and passed the 0.5-point gate:

- **Gate cell (`clean_128`):** ours **50.3045 mAP / 75.4751% rank-1** vs frozen reference **50.2810 mAP / 75.3266% rank-1** (diff **+0.0235 mAP**, **+0.1485 rank-1**; tolerance 0.50 pp).
- **All 8 overlapping reference cells (`clean` and `dim` at 32, 48, 64, 128 px):** largest absolute differences were **0.0403 mAP** (`dim_128`) and **0.3266 rank-1** (`clean_64`). Mean gallery luma matched the reference within `1.5e-8` on every cell.

## 3. Market-1501 test bake-off (unseen identities)

All test evaluations use 3,368 clean native 128 px queries across 750 unseen identities against 15,913 gallery crops (3,819 junk `-1` crops dropped; 2,798 distractor `0` crops kept; same-ID same-camera gallery matches dropped per query). All 95% confidence intervals use 2,000 identity-level bootstrap draws (seed 413). Grayscale (`gray`), replicated red channel (`nir_proxy`), and darkened grayscale (`dim_gray`) are visible-light proxies, not real infrared footage.

### Primary night 4-cell summary (`gray_48`, `gray_64`, `dim_gray_48`, `dim_gray_64`)

| Model | n queries (IDs) | Mean mAP [95% CI] | Mean rank-1 % [95% CI] | Paired delta mAP vs SOLIDER [95% CI] | Paired delta rank-1 vs SOLIDER [95% CI] |
|---|---:|---|---|---|---|
| SOLIDER Swin-Small | 3368 (750) | 22.65 [21.52, 23.85] | 42.61 [40.73, 44.40] | Reference (0.00) | Reference (0.00) |
| PersonViT ViT-S/16 | 3368 (750) | 13.45 [12.73, 14.24] | 26.71 [25.46, 27.96] | -9.20 [-9.94, -8.47] | -15.89 [-17.36, -14.38] |
| TransReID-SSL ViT-S/16 | 3368 (750) | 7.97 [7.26, 8.73] | 15.02 [13.71, 16.36] | -14.68 [-15.52, -13.86] | -27.58 [-29.23, -25.93] |
| CLIP-ReID ViT-B/16 | 3368 (750) | 9.39 [8.69, 10.13] | 20.59 [19.24, 22.06] | -13.26 [-14.10, -12.41] | -22.02 [-23.62, -20.32] |

### Complete bake-off table (all 4 models x 5 conditions x 4 heights, n = 3,368 queries / 750 IDs)

| Condition | Height (px) | SOLIDER mAP [95% CI] | SOLIDER R1 [95% CI] | PersonViT mAP [95% CI] | PersonViT R1 [95% CI] | TransReID-SSL mAP [95% CI] | TransReID-SSL R1 [95% CI] | CLIP-ReID mAP [95% CI] | CLIP-ReID R1 [95% CI] |
|---|---:|---|---|---|---|---|---|---|---|
| clean | 32 | 55.19 [53.45, 56.93] | 79.93 [78.14, 81.85] | 46.28 [44.50, 48.03] | 71.59 [69.37, 73.70] | 34.64 [33.06, 36.24] | 61.31 [59.14, 63.60] | 33.64 [32.11, 35.19] | 61.58 [59.46, 63.68] |
| clean | 48 | 64.62 [62.96, 66.28] | 86.55 [84.98, 87.99] | 55.99 [54.28, 57.71] | 78.83 [76.93, 80.54] | 44.17 [42.49, 45.84] | 70.49 [68.28, 72.58] | 42.50 [40.92, 44.18] | 70.81 [68.89, 72.86] |
| clean | 64 | 69.69 [68.07, 71.33] | 88.06 [86.65, 89.46] | 60.12 [58.39, 61.86] | 80.43 [78.67, 82.09] | 50.55 [48.88, 52.27] | 75.03 [73.08, 76.94] | 48.02 [46.38, 49.79] | 74.23 [72.36, 76.14] |
| clean | 128 | 71.22 [69.66, 72.85] | 89.37 [88.09, 90.58] | 61.99 [60.27, 63.73] | 80.88 [79.20, 82.53] | 51.91 [50.21, 53.65] | 76.13 [74.33, 78.00] | 50.30 [48.64, 52.06] | 75.48 [73.72, 77.23] |
| dim | 32 | 10.35 [9.47, 11.24] | 24.14 [21.93, 26.57] | 2.55 [2.19, 2.96] | 6.56 [5.22, 7.93] | 5.30 [4.70, 5.92] | 11.88 [10.24, 13.66] | 6.21 [5.54, 6.92] | 14.22 [12.35, 16.15] |
| dim | 48 | 18.50 [17.30, 19.79] | 40.29 [37.79, 42.87] | 3.63 [3.19, 4.10] | 10.72 [9.09, 12.50] | 11.08 [10.14, 12.00] | 23.04 [20.87, 25.14] | 11.51 [10.54, 12.51] | 26.99 [24.82, 29.34] |
| dim | 64 | 29.96 [28.42, 31.54] | 54.96 [52.37, 57.50] | 4.93 [4.37, 5.54] | 15.32 [13.34, 17.38] | 20.09 [18.78, 21.45] | 38.30 [35.91, 40.74] | 19.10 [17.87, 20.37] | 39.37 [37.01, 41.74] |
| dim | 128 | 54.46 [52.71, 56.15] | 77.14 [75.17, 79.16] | 8.53 [7.71, 9.44] | 23.84 [21.52, 26.32] | 37.44 [35.83, 39.04] | 60.96 [58.73, 63.22] | 36.28 [34.75, 37.86] | 62.08 [59.92, 64.36] |
| gray | 32 | 18.14 [16.93, 19.45] | 37.56 [35.04, 40.10] | 13.49 [12.58, 14.47] | 30.46 [28.20, 32.66] | 6.20 [5.56, 6.89] | 11.55 [9.90, 13.24] | 6.21 [5.60, 6.87] | 14.19 [12.53, 15.90] |
| gray | 48 | 30.19 [28.60, 31.86] | 54.96 [52.40, 57.37] | 22.59 [21.25, 23.99] | 46.32 [43.96, 48.66] | 10.45 [9.49, 11.50] | 20.13 [18.04, 22.22] | 11.97 [11.06, 13.02] | 27.46 [25.44, 29.63] |
| gray | 64 | 39.36 [37.55, 41.17] | 65.53 [63.19, 67.69] | 28.66 [27.19, 30.19] | 54.01 [51.65, 56.48] | 14.87 [13.62, 16.14] | 27.79 [25.50, 30.07] | 18.46 [17.20, 19.77] | 38.45 [36.22, 40.77] |
| gray | 128 | 45.83 [44.05, 47.59] | 71.85 [69.60, 73.87] | 32.01 [30.45, 33.67] | 57.21 [54.92, 59.59] | 16.60 [15.29, 17.96] | 30.46 [28.15, 32.84] | 23.12 [21.69, 24.64] | 45.10 [42.94, 47.54] |
| nir_proxy | 32 | 14.02 [12.87, 15.25] | 29.42 [27.05, 31.92] | 10.99 [10.13, 11.92] | 24.61 [22.46, 26.69] | 5.17 [4.58, 5.82] | 9.03 [7.61, 10.50] | 5.52 [4.90, 6.21] | 13.03 [11.37, 14.79] |
| nir_proxy | 48 | 23.81 [22.23, 25.46] | 43.76 [41.14, 46.38] | 18.62 [17.35, 20.02] | 37.35 [34.88, 39.86] | 8.86 [7.94, 9.86] | 16.18 [14.21, 18.20] | 10.27 [9.34, 11.29] | 23.28 [21.24, 25.40] |
| nir_proxy | 64 | 31.96 [30.11, 33.74] | 54.45 [51.86, 57.07] | 24.19 [22.68, 25.77] | 45.13 [42.69, 47.74] | 12.67 [11.48, 13.92] | 22.83 [20.65, 25.07] | 16.07 [14.84, 17.34] | 34.17 [31.70, 36.64] |
| nir_proxy | 128 | 38.56 [36.67, 40.48] | 60.84 [58.21, 63.36] | 27.61 [25.94, 29.33] | 48.96 [46.48, 51.51] | 14.43 [13.10, 15.80] | 25.98 [23.73, 28.32] | 20.47 [19.01, 21.91] | 40.29 [37.93, 42.83] |
| dim_gray | 32 | 3.67 [3.28, 4.11] | 8.67 [7.26, 10.17] | 0.68 [0.55, 0.82] | 1.75 [1.06, 2.51] | 1.26 [1.06, 1.50] | 2.11 [1.46, 2.90] | 1.15 [0.95, 1.43] | 2.43 [1.68, 3.27] |
| dim_gray | 48 | 7.63 [6.93, 8.39] | 19.12 [17.06, 21.21] | 1.02 [0.81, 1.26] | 2.55 [1.67, 3.53] | 2.27 [1.93, 2.65] | 4.10 [3.15, 5.07] | 2.40 [2.07, 2.81] | 5.58 [4.54, 6.74] |
| dim_gray | 64 | 13.41 [12.39, 14.51] | 30.82 [28.34, 33.28] | 1.52 [1.21, 1.91] | 3.98 [2.90, 5.17] | 4.28 [3.69, 4.97] | 8.08 [6.68, 9.55] | 4.71 [4.17, 5.36] | 10.87 [9.36, 12.43] |
| dim_gray | 128 | 30.80 [29.19, 32.50] | 53.53 [50.97, 56.03] | 2.39 [1.97, 2.89] | 7.19 [5.67, 8.74] | 11.17 [10.17, 12.27] | 22.00 [19.97, 24.03] | 12.16 [11.19, 13.24] | 27.82 [25.79, 30.02] |

### Paired differences: SOLIDER minus each challenger (all 20 cells, n = 3,368 queries / 750 IDs)

| Cell | SOLIDER - CLIP-ReID mAP [95% CI] | SOLIDER - CLIP-ReID R1 [95% CI] | SOLIDER - PersonViT mAP [95% CI] | SOLIDER - PersonViT R1 [95% CI] | SOLIDER - TransReID-SSL mAP [95% CI] | SOLIDER - TransReID-SSL R1 [95% CI] |
|---|---|---|---|---|---|---|
| clean_32 | +21.54 [+20.30, +22.95] | +18.35 [+16.41, +20.46] | +8.91 [+7.84, +10.00] | +8.34 [+6.56, +10.14] | +20.55 [+19.48, +21.69] | +18.62 [+16.63, +20.48] |
| clean_48 | +22.13 [+20.93, +23.47] | +15.74 [+14.02, +17.43] | +8.63 [+7.63, +9.59] | +7.72 [+6.37, +9.06] | +20.45 [+19.41, +21.54] | +16.06 [+14.34, +17.78] |
| clean_64 | +21.67 [+20.48, +22.97] | +13.84 [+12.22, +15.57] | +9.57 [+8.57, +10.54] | +7.63 [+6.40, +8.91] | +19.14 [+18.10, +20.24] | +13.03 [+11.42, +14.52] |
| clean_128 | +20.91 [+19.76, +22.18] | +13.90 [+12.42, +15.39] | +9.23 [+8.28, +10.17] | +8.49 [+7.23, +9.80] | +19.31 [+18.17, +20.43] | +13.24 [+11.69, +14.82] |
| dim_32 | +4.14 [+3.44, +4.86] | +9.92 [+7.55, +12.32] | +7.80 [+7.01, +8.60] | +17.58 [+15.31, +19.86] | +5.05 [+4.47, +5.65] | +12.26 [+10.03, +14.36] |
| dim_48 | +6.98 [+6.06, +7.95] | +13.30 [+11.02, +15.64] | +14.87 [+13.80, +16.04] | +29.57 [+26.92, +32.32] | +7.42 [+6.58, +8.31] | +17.25 [+14.99, +19.47] |
| dim_64 | +10.86 [+9.75, +12.06] | +15.59 [+13.25, +17.95] | +25.03 [+23.62, +26.48] | +39.64 [+37.05, +42.38] | +9.87 [+8.80, +11.00] | +16.66 [+14.36, +18.97] |
| dim_128 | +18.18 [+16.90, +19.53] | +15.05 [+13.08, +17.00] | +45.92 [+44.32, +47.59] | +53.30 [+50.73, +55.96] | +17.01 [+15.85, +18.18] | +16.18 [+14.34, +18.12] |
| gray_32 | +11.93 [+10.89, +12.98] | +23.37 [+20.77, +25.89] | +4.65 [+3.73, +5.59] | +7.10 [+4.53, +9.61] | +11.94 [+10.94, +12.97] | +26.01 [+23.53, +28.55] |
| gray_48 | +18.21 [+16.96, +19.41] | +27.49 [+25.00, +29.92] | +7.60 [+6.62, +8.58] | +8.64 [+6.36, +10.86] | +19.74 [+18.51, +20.97] | +34.83 [+32.26, +37.51] |
| gray_64 | +20.90 [+19.64, +22.19] | +27.08 [+24.86, +29.30] | +10.70 [+9.65, +11.74] | +11.52 [+9.38, +13.56] | +24.49 [+23.25, +25.80] | +37.74 [+35.48, +40.16] |
| gray_128 | +22.70 [+21.34, +24.04] | +26.75 [+24.25, +28.99] | +13.82 [+12.70, +14.92] | +14.64 [+12.35, +16.82] | +29.23 [+27.90, +30.58] | +41.39 [+38.89, +43.81] |
| nir_proxy_32 | +8.50 [+7.56, +9.46] | +16.39 [+14.03, +18.84] | +3.02 [+2.19, +3.87] | +4.81 [+2.53, +7.13] | +8.85 [+7.92, +9.79] | +20.40 [+17.98, +22.69] |
| nir_proxy_48 | +13.54 [+12.30, +14.73] | +20.49 [+18.04, +23.01] | +5.18 [+4.22, +6.12] | +6.41 [+4.05, +8.64] | +14.95 [+13.77, +16.14] | +27.58 [+25.19, +30.09] |
| nir_proxy_64 | +15.90 [+14.65, +17.15] | +20.28 [+17.85, +22.74] | +7.77 [+6.76, +8.76] | +9.32 [+6.98, +11.56] | +19.29 [+18.00, +20.50] | +31.62 [+29.25, +33.95] |
| nir_proxy_128 | +18.09 [+16.80, +19.39] | +20.55 [+18.21, +22.83] | +10.95 [+9.84, +11.98] | +11.88 [+9.66, +13.95] | +24.13 [+22.76, +25.48] | +34.86 [+32.37, +37.18] |
| dim_gray_32 | +2.51 [+2.20, +2.84] | +6.24 [+4.76, +7.81] | +2.99 [+2.61, +3.43] | +6.92 [+5.34, +8.56] | +2.41 [+2.09, +2.76] | +6.56 [+5.18, +8.07] |
| dim_gray_48 | +5.23 [+4.66, +5.83] | +13.54 [+11.38, +15.62] | +6.61 [+5.93, +7.35] | +16.57 [+14.39, +18.79] | +5.36 [+4.80, +5.96] | +15.02 [+12.97, +17.17] |
| dim_gray_64 | +8.70 [+7.86, +9.59] | +19.95 [+17.49, +22.48] | +11.90 [+10.94, +12.93] | +26.84 [+24.42, +29.30] | +9.13 [+8.33, +9.98] | +22.74 [+20.41, +25.17] |
| dim_gray_128 | +18.64 [+17.36, +19.91] | +25.71 [+23.23, +28.15] | +28.41 [+26.89, +29.96] | +46.35 [+43.69, +49.05] | +19.63 [+18.38, +20.86] | +31.53 [+29.02, +33.88] |

Notable failure mode: PersonViT ViT-S/16 was second-best on `clean` (61.99 mAP at 128 px) and `gray` (32.01 mAP at 128 px), but collapsed whenever gamma darkening was applied (`dim_128` fell to 8.53 mAP vs SOLIDER 54.46 mAP; `dim_gray_48` fell to 1.02 mAP / 2.55% rank-1). Every paired 95% interval between SOLIDER and each of the other three models stayed strictly positive across all 20 cells.

## 4. Re-ID techniques on SOLIDER Swin-Small

All techniques were evaluated on Market-1501 test using validation-selected settings (`k1=20, k2=6, original_weight=0.6` for k-reciprocal re-ranking; `top_k=20, confirmed_weight=0.75` for confirmed-sighting expansion). Multi-query pooling added 11,831 non-duplicate `gt_bbox` support crops covering 3,354 of 3,368 queries. Ensemble concatenates equally weighted L2-normalised SOLIDER and PersonViT embeddings.

### Flip TTA, multi-query pooling, SOLIDER+PersonViT ensemble, and k-reciprocal re-ranking (all 20 cells, n = 3,368 queries / 750 IDs)

Values show paired gain over single-query SOLIDER (`delta mAP [95% CI] / delta rank-1 [95% CI]`).

| Cell | SOLIDER base (mAP / R1) | Flip TTA gain (mAP / R1) | Multi-query gain (mAP / R1) | Ensemble gain (mAP / R1) | k-reciprocal gain (mAP / R1) |
|---|---|---|---|---|---|
| clean_32 | 55.19 / 79.93 | +0.98 [+0.78, +1.16] / +0.86 [+0.15, +1.55] | +4.34 [+3.90, +4.82] / +3.56 [+2.52, +4.55] | -6.04 [-7.03, -5.06] / -5.31 [-6.98, -3.70] | +19.88 [+18.87, +20.89] / +4.72 [+3.38, +5.98] |
| clean_48 | 64.62 / 86.55 | +0.95 [+0.76, +1.14] / +0.12 [-0.50, +0.72] | +4.88 [+4.41, +5.39] / +2.97 [+2.09, +3.91] | -6.01 [-6.92, -5.06] / -5.61 [-6.88, -4.33] | +17.49 [+16.58, +18.44] / +2.94 [+1.98, +3.88] |
| clean_64 | 69.69 / 88.06 | +0.87 [+0.68, +1.06] / +0.71 [+0.23, +1.21] | +5.00 [+4.52, +5.52] / +3.47 [+2.57, +4.38] | -7.01 [-7.90, -6.09] / -5.34 [-6.54, -4.20] | +14.86 [+14.04, +15.72] / +1.99 [+1.10, +2.85] |
| clean_128 | 71.22 / 89.37 | +0.96 [+0.78, +1.14] / +0.86 [+0.30, +1.47] | +4.87 [+4.38, +5.38] / +2.85 [+2.05, +3.66] | -6.75 [-7.63, -5.87] / -6.26 [-7.43, -5.13] | +14.18 [+13.33, +15.04] / +0.83 [-0.03, +1.67] |
| dim_32 | 10.35 / 24.14 | +0.45 [+0.31, +0.59] / +0.12 [-0.95, +1.20] | +0.66 [+0.48, +0.84] / +2.14 [+1.07, +3.25] | -7.14 [-7.92, -6.39] / -15.47 [-17.73, -13.16] | +0.99 [+0.67, +1.31] / -0.30 [-1.65, +0.96] |
| dim_48 | 18.50 / 40.29 | +0.91 [+0.73, +1.09] / +0.62 [-0.54, +1.69] | +1.07 [+0.82, +1.32] / +2.70 [+1.45, +4.00] | -13.85 [-14.98, -12.84] / -27.08 [-29.76, -24.41] | +4.47 [+3.68, +5.20] / -2.58 [-4.63, -0.54] |
| dim_64 | 29.96 / 54.96 | +1.39 [+1.20, +1.58] / +1.66 [+0.69, +2.64] | +2.13 [+1.80, +2.47] / +3.98 [+2.80, +5.18] | -23.72 [-25.13, -22.36] / -36.73 [-39.53, -34.13] | +9.84 [+8.74, +10.90] / -1.57 [-3.78, +0.69] |
| dim_128 | 54.46 / 77.14 | +1.41 [+1.23, +1.59] / +1.16 [+0.42, +1.89] | +4.18 [+3.73, +4.65] / +3.47 [+2.42, +4.54] | -43.97 [-45.61, -42.38] / -49.52 [-52.14, -47.01] | +20.14 [+19.05, +21.29] / +5.76 [+4.09, +7.25] |
| gray_32 | 18.14 / 37.56 | +0.89 [+0.70, +1.08] / +0.71 [-0.33, +1.81] | +1.14 [+0.85, +1.45] / +2.46 [+1.19, +3.78] | -3.11 [-4.00, -2.25] / -3.71 [-6.19, -1.23] | +5.35 [+4.63, +6.12] / -0.03 [-1.94, +1.98] |
| gray_48 | 30.19 / 54.96 | +1.15 [+0.94, +1.37] / +1.13 [+0.09, +2.24] | +2.15 [+1.74, +2.59] / +2.79 [+1.46, +4.26] | -5.53 [-6.48, -4.63] / -5.20 [-7.42, -2.99] | +12.21 [+11.09, +13.31] / +3.33 [+1.32, +5.22] |
| gray_64 | 39.36 / 65.53 | +1.30 [+1.10, +1.52] / +0.74 [-0.15, +1.66] | +3.01 [+2.53, +3.49] / +3.12 [+1.98, +4.36] | -8.21 [-9.16, -7.24] / -7.87 [-9.81, -5.82] | +16.94 [+15.70, +18.19] / +3.80 [+2.13, +5.56] |
| gray_128 | 45.83 / 71.85 | +1.30 [+1.09, +1.52] / +0.83 [-0.06, +1.79] | +3.72 [+3.25, +4.23] / +3.36 [+2.07, +4.63] | -10.94 [-11.96, -9.93] / -11.25 [-13.30, -9.00] | +18.09 [+16.97, +19.26] / +4.54 [+2.85, +6.16] |
| nir_proxy_32 | 14.02 / 29.42 | +0.66 [+0.50, +0.82] / +0.27 [-0.78, +1.26] | +0.85 [+0.61, +1.10] / +2.11 [+0.85, +3.35] | -1.80 [-2.60, -1.01] / -1.69 [-3.93, +0.59] | +3.73 [+3.12, +4.36] / +1.25 [-0.45, +2.93] |
| nir_proxy_48 | 23.81 / 43.76 | +0.88 [+0.69, +1.07] / +0.80 [-0.12, +1.74] | +1.65 [+1.29, +2.03] / +2.35 [+1.08, +3.69] | -3.53 [-4.38, -2.68] / -3.65 [-5.80, -1.48] | +9.14 [+8.20, +10.16] / +0.77 [-1.05, +2.62] |
| nir_proxy_64 | 31.96 / 54.45 | +1.23 [+1.03, +1.42] / +1.16 [+0.21, +2.12] | +2.51 [+2.06, +2.99] / +3.36 [+2.17, +4.61] | -5.70 [-6.60, -4.75] / -5.76 [-7.83, -3.52] | +14.43 [+13.26, +15.67] / +4.13 [+2.30, +5.97] |
| nir_proxy_128 | 38.56 / 60.84 | +1.19 [+0.99, +1.39] / +1.13 [+0.30, +1.97] | +3.26 [+2.76, +3.75] / +4.57 [+3.23, +5.92] | -8.48 [-9.44, -7.46] / -8.22 [-10.20, -6.06] | +16.54 [+15.34, +17.80] / +5.64 [+3.87, +7.43] |
| dim_gray_32 | 3.67 / 8.67 | +0.25 [+0.14, +0.35] / +0.33 [-0.60, +1.21] | +0.20 [+0.10, +0.29] / +0.50 [-0.24, +1.26] | -2.77 [-3.20, -2.41] / -6.53 [-8.22, -5.01] | +0.13 [+0.04, +0.24] / +0.21 [-0.30, +0.71] |
| dim_gray_48 | 7.63 / 19.12 | +0.41 [+0.29, +0.54] / +0.86 [-0.12, +1.89] | +0.39 [+0.24, +0.55] / +0.98 [-0.09, +2.03] | -6.29 [-7.03, -5.62] / -16.06 [-18.27, -13.91] | +0.93 [+0.64, +1.26] / +0.45 [-0.66, +1.48] |
| dim_gray_64 | 13.41 / 30.82 | +0.71 [+0.56, +0.87] / +0.74 [-0.27, +1.69] | +0.73 [+0.50, +0.96] / +0.98 [-0.18, +2.14] | -11.44 [-12.45, -10.49] / -25.74 [-28.23, -23.36] | +3.25 [+2.58, +3.89] / -1.04 [-2.72, +0.66] |
| dim_gray_128 | 30.80 / 53.53 | +1.35 [+1.16, +1.53] / +1.16 [+0.27, +2.12] | +2.43 [+2.02, +2.86] / +2.76 [+1.47, +4.16] | -27.73 [-29.27, -26.24] / -45.19 [-47.88, -42.44] | +11.89 [+10.72, +13.05] / +1.13 [-0.83, +3.00] |

### Confirmed-sighting query expansion (oracle top-20 confirmation, 16 night cells)

This is an oracle confirmation experiment: if a true positive appears in the top 20 ranks of the night gallery, the highest-ranked true positive is treated as reviewer-confirmed and fused with the daytime query (`0.25 * q + 0.75 * g_confirmed`). Both arms remove the confirmed crop (`confirmed_expansion`) or the entire confirming camera (`expansion_unseen_camera`) before re-scoring the remaining gallery. Queries with no remaining positive after removal are excluded from that arm's mean (`n` shown below).

| Cell | Confirmed in top-20 (rate) | Same-cam allowed: all scorable gain mAP [95% CI] / R1 [95% CI] (n_q) | Same-cam allowed: confirmed-only gain mAP [95% CI] / R1 [95% CI] (n_q, n_id) | Unseen-cam only: all scorable gain mAP [95% CI] / R1 [95% CI] (n_q) | Unseen-cam only: confirmed-only gain mAP [95% CI] / R1 [95% CI] (n_q, n_id) |
|---|---|---|---|---|---|
| dim_32 | 2144 (63.7%) | +8.52 [+7.87, +9.19] / +26.72 [+24.41, +28.99] (3365) | +13.39 [+12.54, +14.26] / +41.99 [+38.86, +45.00] (2141, 611) | +5.27 [+4.69, +5.85] / +12.50 [+10.76, +14.30] (3359) | +8.30 [+7.45, +9.17] / +19.67 [+17.04, +22.29] (2135, 605) |
| dim_48 | 2587 (76.8%) | +12.43 [+11.70, +13.23] / +33.20 [+30.93, +35.47] (3364) | +16.18 [+15.36, +17.08] / +43.24 [+40.54, +45.91] (2583, 672) | +8.69 [+7.98, +9.46] / +19.33 [+17.42, +21.36] (3357) | +11.33 [+10.48, +12.21] / +25.19 [+22.81, +27.82] (2576, 665) |
| dim_64 | 2912 (86.5%) | +14.72 [+13.97, +15.52] / +32.51 [+30.41, +34.63] (3365) | +17.03 [+16.13, +17.88] / +37.61 [+35.17, +40.12] (2909, 714) | +11.03 [+10.30, +11.81] / +20.05 [+18.18, +22.12] (3347) | +12.77 [+11.89, +13.59] / +23.21 [+21.03, +25.41] (2891, 699) |
| dim_128 | 3219 (95.6%) | +15.74 [+14.91, +16.53] / +23.62 [+21.82, +25.36] (3358) | +16.47 [+15.61, +17.28] / +24.71 [+22.84, +26.58] (3209, 741) | +14.31 [+13.50, +15.15] / +18.91 [+17.30, +20.61] (3332) | +14.98 [+14.15, +15.83] / +19.79 [+18.08, +21.39] (3183, 723) |
| gray_32 | 2621 (77.8%) | +14.38 [+13.59, +15.30] / +37.37 [+35.05, +39.75] (3361) | +18.49 [+17.49, +19.52] / +48.05 [+45.31, +50.80] (2614, 703) | +10.93 [+10.11, +11.78] / +23.95 [+21.77, +26.11] (3348) | +14.07 [+13.04, +15.08] / +30.83 [+28.28, +33.47] (2601, 691) |
| gray_48 | 2963 (88.0%) | +18.78 [+17.85, +19.77] / +37.94 [+35.75, +40.13] (3361) | +21.35 [+20.28, +22.52] / +43.13 [+40.74, +45.65] (2956, 727) | +15.50 [+14.49, +16.51] / +27.96 [+25.59, +30.29] (3341) | +17.64 [+16.58, +18.77] / +31.81 [+29.45, +34.26] (2936, 710) |
| gray_64 | 3108 (92.3%) | +19.34 [+18.40, +20.30] / +33.14 [+31.15, +35.25] (3361) | +20.96 [+19.96, +21.93] / +35.92 [+33.66, +38.21] (3101, 738) | +16.84 [+15.95, +17.78] / +26.51 [+24.58, +28.60] (3338) | +18.26 [+17.20, +19.25] / +28.75 [+26.58, +30.95] (3078, 720) |
| gray_128 | 3176 (94.3%) | +18.40 [+17.49, +19.31] / +29.03 [+27.12, +31.01] (3359) | +19.51 [+18.58, +20.52] / +30.79 [+28.79, +32.85] (3167, 741) | +16.51 [+15.60, +17.48] / +25.32 [+23.35, +27.28] (3333) | +17.52 [+16.57, +18.49] / +26.87 [+24.94, +28.92] (3141, 719) |
| nir_proxy_32 | 2284 (67.8%) | +12.43 [+11.60, +13.34] / +33.92 [+31.75, +36.24] (3364) | +18.35 [+17.21, +19.46] / +50.04 [+47.06, +53.06] (2280, 640) | +9.23 [+8.37, +10.07] / +21.12 [+19.02, +23.36] (3352) | +13.63 [+12.49, +14.75] / +31.22 [+28.29, +34.01] (2268, 629) |
| nir_proxy_48 | 2672 (79.3%) | +16.83 [+15.82, +17.87] / +37.15 [+34.99, +39.46] (3362) | +21.23 [+20.12, +22.35] / +46.85 [+44.26, +49.53] (2666, 678) | +13.70 [+12.67, +14.68] / +26.35 [+24.22, +28.60] (3343) | +17.30 [+16.22, +18.45] / +33.28 [+30.83, +35.93] (2647, 661) |
| nir_proxy_64 | 2856 (84.8%) | +18.44 [+17.47, +19.37] / +35.35 [+33.25, +37.47] (3361) | +21.75 [+20.63, +22.84] / +41.70 [+39.24, +44.23] (2849, 704) | +15.74 [+14.77, +16.74] / +26.77 [+24.75, +28.84] (3340) | +18.59 [+17.51, +19.67] / +31.61 [+29.37, +34.06] (2828, 687) |
| nir_proxy_128 | 2979 (88.5%) | +18.66 [+17.75, +19.60] / +31.99 [+29.96, +34.04] (3360) | +21.10 [+20.08, +22.13] / +36.18 [+33.82, +38.57] (2971, 719) | +16.44 [+15.55, +17.42] / +26.46 [+24.57, +28.42] (3337) | +18.61 [+17.64, +19.65] / +29.95 [+27.68, +32.09] (2948, 699) |
| dim_gray_32 | 1428 (42.4%) | +3.09 [+2.69, +3.56] / +12.27 [+10.49, +14.01] (3366) | +7.29 [+6.50, +8.24] / +28.96 [+25.37, +32.77] (1426, 485) | +1.77 [+1.45, +2.14] / +5.30 [+4.12, +6.53] (3360) | +4.18 [+3.45, +4.97] / +12.54 [+9.89, +15.07] (1420, 479) |
| dim_gray_48 | 1903 (56.5%) | +6.68 [+6.10, +7.28] / +23.49 [+21.44, +25.73] (3367) | +11.83 [+10.93, +12.70] / +41.59 [+38.28, +44.86] (1902, 590) | +4.14 [+3.62, +4.68] / +11.19 [+9.50, +13.01] (3360) | +7.33 [+6.50, +8.22] / +19.84 [+17.12, +22.65] (1895, 584) |
| dim_gray_64 | 2336 (69.4%) | +11.35 [+10.65, +12.10] / +32.62 [+30.40, +35.00] (3366) | +16.37 [+15.48, +17.34] / +47.04 [+44.23, +49.89] (2334, 658) | +7.70 [+7.03, +8.42] / +17.34 [+15.45, +19.28] (3356) | +11.12 [+10.22, +11.98] / +25.04 [+22.35, +27.64] (2324, 649) |
| dim_gray_128 | 2905 (86.3%) | +18.77 [+17.89, +19.61] / +36.49 [+34.45, +38.61] (3363) | +21.76 [+20.75, +22.74] / +42.31 [+39.85, +44.75] (2900, 720) | +15.47 [+14.55, +16.42] / +25.96 [+23.77, +28.02] (3347) | +17.95 [+16.95, +18.93] / +30.13 [+27.57, +32.55] (2884, 706) |

Operational reading: confirmed-sighting expansion is not an artifact of matching the same camera twice. Across all 16 night cells, excluding the entire confirming camera still retained roughly 62% to 88% of the all-query mAP gain (for example, +15.50 vs +18.78 mAP on `gray_48`; +7.70 vs +11.35 mAP on `dim_gray_64`; +4.14 vs +6.68 mAP on `dim_gray_48`). The key operational caveat is that a real reviewer must spot the match in the top 20 and avoid confirming a false look-alike.

## 5. Clothing-colour fading test

Official Market-1501 test attributes (`market_attribute.mat`) cover 13,115 of 15,913 gallery crops (750 labelled identities). Filtering to single-colour ground-truth labels yields **n = 11,966 crops (681 IDs)** for upper-body colour (8 classes: black, white, red, purple, yellow, gray, blue, green; uniform chance 12.50%, majority class white 29.17%) and **n = 12,327 crops (706 IDs)** for lower-body colour (9 prompt classes: black, white, pink, purple, yellow, gray, blue, green, brown; `purple` has 0 test crops so 8 populated classes = 12.50% populated-class chance, uniform prompt chance 11.11%, majority class black 41.09%). Prompts were fixed in `PLAN.md`: `"a photo of a person wearing a {colour} top"` and `"a photo of a person in {colour} lower-body clothing"`, full crop resized to 224 x 224, native logit scaling, softmax over the 8 or 9 prompts. Confident wrong (`CW`) means top-1 prediction wrong with softmax probability > 0.5.

### Upper-body clothing colour (n = 11,966 crops, 681 IDs; uniform chance 12.50%, majority 29.17%)

| Condition | Height (px) | CLIP acc [95% CI] | CLIP macro | CLIP CW >0.5 [95% CI] | SigLIP 2 acc [95% CI] | SigLIP 2 macro | SigLIP 2 CW >0.5 [95% CI] |
|---|---:|---|---:|---|---|---:|---|
| clean | 32 | 54.43 [51.67, 57.27] | 60.35 | 12.76 [11.32, 14.08] | 71.54 [68.91, 74.23] | 73.40 | 18.32 [16.30, 20.36] |
| clean | 48 | 51.34 [48.44, 54.38] | 58.75 | 14.18 [12.65, 15.74] | 71.96 [69.43, 74.62] | 73.77 | 18.96 [16.90, 20.97] |
| clean | 64 | 49.07 [46.15, 52.18] | 57.52 | 14.62 [12.98, 16.22] | 70.76 [68.22, 73.38] | 72.79 | 18.85 [16.78, 20.82] |
| clean | 128 | 49.84 [47.01, 52.84] | 59.27 | 11.96 [10.53, 13.39] | 69.58 [67.01, 72.21] | 70.86 | 18.50 [16.53, 20.45] |
| dim | 32 | 20.57 [17.65, 23.67] | 21.40 | 72.97 [69.90, 75.90] | 22.36 [19.51, 25.51] | 26.67 | 37.75 [35.40, 40.04] |
| dim | 48 | 27.82 [24.85, 30.93] | 31.15 | 42.60 [40.20, 44.81] | 26.16 [23.13, 29.31] | 29.82 | 57.43 [54.53, 60.21] |
| dim | 64 | 45.85 [42.90, 48.81] | 50.46 | 19.03 [17.30, 20.69] | 34.38 [31.34, 37.57] | 37.42 | 51.12 [48.19, 53.94] |
| dim | 128 | 50.68 [47.78, 53.83] | 60.43 | 14.13 [12.60, 15.58] | 58.61 [55.47, 61.69] | 58.85 | 29.84 [27.25, 32.36] |
| gray | 32 | 27.39 [24.48, 30.14] | 20.38 | 32.85 [30.85, 34.74] | 37.47 [34.32, 40.53] | 24.32 | 27.18 [25.31, 29.17] |
| gray | 48 | 25.89 [23.07, 28.64] | 19.63 | 26.97 [25.10, 28.76] | 43.26 [39.80, 46.62] | 26.93 | 18.14 [16.46, 19.98] |
| gray | 64 | 24.64 [21.69, 27.50] | 18.89 | 24.98 [23.13, 26.75] | 44.66 [41.13, 48.12] | 28.24 | 13.47 [12.01, 15.05] |
| gray | 128 | 24.96 [22.06, 27.93] | 19.23 | 18.55 [17.04, 19.99] | 45.85 [42.26, 49.23] | 29.12 | 12.12 [10.63, 13.76] |
| nir_proxy | 32 | 27.37 [24.56, 30.10] | 20.18 | 31.16 [29.29, 33.05] | 36.47 [33.37, 39.45] | 23.70 | 29.30 [27.33, 31.43] |
| nir_proxy | 48 | 26.84 [24.05, 29.57] | 19.97 | 24.79 [23.07, 26.51] | 42.08 [38.58, 45.39] | 26.01 | 22.28 [20.25, 24.50] |
| nir_proxy | 64 | 25.42 [22.58, 28.26] | 19.23 | 22.82 [21.12, 24.49] | 43.62 [40.04, 47.12] | 27.38 | 16.71 [14.81, 18.76] |
| nir_proxy | 128 | 25.46 [22.53, 28.40] | 19.52 | 16.55 [15.18, 17.88] | 44.94 [41.33, 48.46] | 28.11 | 14.43 [12.65, 16.46] |
| dim_gray | 32 | 14.72 [11.81, 17.80] | 12.51 | 84.24 [81.19, 87.04] | 14.70 [11.78, 17.76] | 12.50 | 85.21 [82.16, 88.13] |
| dim_gray | 48 | 15.04 [12.20, 18.08] | 12.79 | 79.06 [76.15, 81.77] | 14.70 [11.78, 17.76] | 12.50 | 83.25 [80.18, 86.04] |
| dim_gray | 64 | 15.96 [13.10, 18.93] | 13.56 | 69.28 [66.61, 71.85] | 14.92 [12.02, 18.00] | 12.64 | 74.31 [71.43, 77.16] |
| dim_gray | 128 | 22.50 [19.43, 25.54] | 18.57 | 46.17 [43.85, 48.50] | 23.94 [20.83, 27.03] | 16.46 | 59.34 [56.36, 62.45] |

### Lower-body clothing colour (n = 12,327 crops, 706 IDs; uniform chance 11.11%, majority 41.09%)

| Condition | Height (px) | CLIP acc [95% CI] | CLIP macro | CLIP CW >0.5 [95% CI] | SigLIP 2 acc [95% CI] | SigLIP 2 macro | SigLIP 2 CW >0.5 [95% CI] |
|---|---:|---|---:|---|---|---:|---|
| clean | 32 | 26.81 [24.01, 29.63] | 27.53 | 24.77 [22.19, 27.59] | 22.54 [19.89, 25.13] | 27.27 | 46.13 [43.34, 48.92] |
| clean | 48 | 23.91 [21.09, 26.60] | 28.00 | 25.82 [23.18, 28.63] | 22.34 [19.76, 24.91] | 27.45 | 46.17 [43.33, 48.96] |
| clean | 64 | 23.17 [20.50, 25.77] | 29.41 | 25.63 [22.92, 28.40] | 22.82 [20.19, 25.33] | 28.66 | 40.83 [37.98, 43.54] |
| clean | 128 | 27.22 [24.41, 29.83] | 33.84 | 22.39 [19.74, 25.17] | 22.61 [19.94, 25.14] | 30.26 | 40.89 [37.95, 43.77] |
| dim | 32 | 36.99 [33.33, 40.72] | 13.77 | 37.32 [34.76, 39.95] | 14.61 [12.84, 16.38] | 7.33 | 9.75 [8.45, 11.09] |
| dim | 48 | 34.35 [30.82, 37.90] | 15.05 | 24.96 [22.96, 26.98] | 29.46 [26.46, 32.58] | 13.30 | 15.02 [13.26, 16.92] |
| dim | 64 | 29.37 [26.26, 32.35] | 18.63 | 22.17 [19.94, 24.61] | 29.49 [26.63, 32.52] | 15.52 | 21.13 [18.91, 23.47] |
| dim | 128 | 29.07 [26.10, 31.95] | 28.75 | 22.49 [20.08, 25.10] | 26.13 [23.43, 28.94] | 21.29 | 37.80 [35.16, 40.57] |
| gray | 32 | 39.86 [36.27, 43.55] | 16.54 | 8.55 [7.19, 9.94] | 26.03 [23.34, 28.75] | 17.60 | 20.72 [19.19, 22.33] |
| gray | 48 | 37.98 [34.45, 41.66] | 19.08 | 5.10 [4.16, 6.08] | 27.01 [24.40, 29.89] | 18.88 | 15.50 [13.68, 17.35] |
| gray | 64 | 36.82 [33.30, 40.42] | 20.29 | 4.06 [3.32, 4.85] | 27.74 [25.14, 30.67] | 19.18 | 9.69 [8.36, 11.08] |
| gray | 128 | 37.60 [34.03, 41.23] | 22.80 | 3.42 [2.66, 4.23] | 24.44 [21.93, 27.23] | 19.20 | 11.39 [9.90, 13.06] |
| nir_proxy | 32 | 39.38 [35.79, 42.98] | 17.24 | 8.11 [6.85, 9.47] | 25.30 [22.77, 27.97] | 17.16 | 22.52 [20.93, 24.21] |
| nir_proxy | 48 | 37.24 [33.78, 40.88] | 19.68 | 4.99 [4.04, 5.98] | 26.07 [23.49, 28.85] | 18.49 | 18.03 [16.12, 19.95] |
| nir_proxy | 64 | 36.78 [33.30, 40.32] | 20.70 | 4.09 [3.29, 4.91] | 26.97 [24.38, 29.78] | 19.03 | 11.66 [10.21, 13.17] |
| nir_proxy | 128 | 37.67 [34.04, 41.31] | 22.58 | 3.68 [2.91, 4.53] | 24.00 [21.43, 26.80] | 18.97 | 12.61 [11.01, 14.28] |
| dim_gray | 32 | 41.09 [36.87, 45.32] | 12.50 | 58.63 [54.47, 62.79] | 40.92 [36.77, 45.07] | 12.50 | 54.71 [50.69, 58.66] |
| dim_gray | 48 | 41.09 [36.87, 45.32] | 12.50 | 56.95 [52.91, 61.00] | 38.44 [34.81, 42.30] | 12.34 | 47.12 [43.54, 50.65] |
| dim_gray | 64 | 41.13 [36.90, 45.33] | 12.60 | 52.84 [48.93, 56.65] | 36.62 [33.41, 40.05] | 13.27 | 23.21 [20.66, 25.55] |
| dim_gray | 128 | 41.13 [37.04, 45.24] | 13.42 | 29.35 [26.69, 32.12] | 36.33 [32.91, 40.18] | 16.08 | 17.67 [15.64, 19.62] |

Key pattern: under `dim_gray` at 32 to 64 px, both CLIP and SigLIP 2 collapse to predicting `"black"` on nearly every crop. Upper-body raw accuracy lands at 14.7% (the exact 1,759 / 11,966 = 14.70% share of black tops), lower-body raw accuracy lands at 41.1% (the exact 5,065 / 12,327 = 41.09% share of black bottoms), macro accuracy drops to 12.5% (1 of 8 populated classes), and upper-body confident wrong rate spikes to 69.3% to 85.2%. Under `gray` and `nir_proxy` without darkening, brightness still separates black, white, and gray, which keeps macro accuracy around 18.9% to 29.1%. This supports the cue-card rule in `BUILD_SPEC.md`: clothing colour cues must be disabled in infrared and low-light regimes.

## 6. Children and age-label slices

Market-1501 publishes four visual age tags (`young`, `teenager`, `adult`, `old`). In Market-1501 test, **young has only 9 queries from 2 identities** (30 gallery crops in the colour test) and **old has 25 queries from 5 identities** (81 upper / 73 lower gallery crops). Both fall below the locked 20-identity minimum for bootstrapping, so counts and point values are reported with **no 95% interval**. `teenager` has 2,907 queries (640 IDs) and `adult` has 427 queries (103 IDs). These labels are visual annotations on university-campus pedestrians and do not verify chronological age.

### Primary night 4-cell retrieval summary by age

| Age stratum | n queries (IDs) | SOLIDER mAP [95% CI] / R1 | PersonViT mAP [95% CI] / R1 | TransReID-SSL mAP [95% CI] / R1 | CLIP-ReID mAP [95% CI] / R1 |
|---|---:|---|---|---|---|
| young | 9 (2) | 22.45 (no CI) / 50.00% | 13.56 (no CI) / 25.00% | 3.90 (no CI) / 8.33% | 28.37 (no CI) / 52.78% |
| teenager | 2907 (640) | 22.02 [20.84, 23.25] / 42.44% | 13.05 [12.25, 13.85] / 26.39% | 7.49 [6.76, 8.25] / 14.41% | 8.88 [8.11, 9.65] / 20.06% |
| adult | 427 (103) | 26.77 [23.14, 30.48] / 43.15% | 15.93 [13.61, 18.36] / 28.40% | 10.78 [8.35, 13.76] / 18.21% | 11.89 [9.44, 14.84] / 23.19% |
| old | 25 (5) | 25.32 (no CI) / 50.00% | 17.00 (no CI) / 36.00% | 17.22 (no CI) / 34.00% | 18.24 (no CI) / 27.00% |

### Representative cell retrieval slices by age (SOLIDER and CLIP-ReID)

| Cell | Model | young (q=9, id=2, no CI) mAP / R1 | teenager (q=2,907, id=640) mAP [95% CI] / R1 | adult (q=427, id=103) mAP [95% CI] / R1 | old (q=25, id=5, no CI) mAP / R1 |
|---|---|---|---|---|---|
| clean_128 | SOLIDER Swin-Small | 54.47 / 77.78% | 71.34 [69.55, 73.10] / 89.78% | 71.26 [66.08, 76.30] / 86.65% | 62.41 / 92.00% |
| clean_128 | CLIP-ReID ViT-B/16 | 57.01 / 88.89% | 50.06 [48.08, 51.95] / 75.89% | 51.85 [46.87, 56.98] / 72.13% | 49.61 / 80.00% |
| dim_128 | SOLIDER Swin-Small | 32.26 / 55.56% | 54.64 [52.64, 56.54] / 77.74% | 54.27 [49.15, 59.38] / 73.54% | 44.60 / 76.00% |
| dim_128 | CLIP-ReID ViT-B/16 | 40.28 / 66.67% | 36.56 [34.78, 38.30] / 63.19% | 34.33 [29.79, 38.84] / 54.80% | 35.56 / 56.00% |
| gray_64 | SOLIDER Swin-Small | 43.80 / 88.89% | 38.35 [36.51, 40.20] / 65.02% | 45.90 [40.58, 51.16] / 68.15% | 43.08 / 72.00% |
| gray_64 | CLIP-ReID ViT-B/16 | 51.46 / 66.67% | 17.43 [16.04, 18.83] / 37.43% | 23.75 [19.59, 27.97] / 44.03% | 35.91 / 52.00% |
| nir_proxy_64 | SOLIDER Swin-Small | 37.49 / 66.67% | 30.83 [28.88, 32.72] / 53.90% | 39.10 [33.58, 44.87] / 57.38% | 40.25 / 64.00% |
| nir_proxy_64 | CLIP-ReID ViT-B/16 | 47.58 / 66.67% | 15.08 [13.74, 16.41] / 33.33% | 20.96 [16.97, 25.00] / 38.17% | 35.96 / 52.00% |
| dim_gray_64 | SOLIDER Swin-Small | 9.21 / 33.33% | 13.10 [12.00, 14.29] / 30.99% | 15.48 [12.14, 19.04] / 28.81% | 15.86 / 44.00% |
| dim_gray_64 | CLIP-ReID ViT-B/16 | 14.74 / 55.56% | 4.52 [3.91, 5.12] / 10.46% | 5.69 [3.55, 8.36] / 12.41% | 7.23 / 16.00% |
| dim_gray_48 | SOLIDER Swin-Small | 5.82 / 11.11% | 7.34 [6.62, 8.08] / 19.16% | 9.74 [7.04, 12.78] / 18.50% | 5.60 / 28.00% |
| dim_gray_48 | CLIP-ReID ViT-B/16 | 6.52 / 22.22% | 2.23 [1.94, 2.52] / 5.30% | 3.48 [1.75, 5.94] / 7.49% | 2.36 / 0.00% |

### Techniques paired mAP gain by age on SOLIDER (representative cells)

| Cell | Method | young (id=2, no CI) | teenager (id=640) [95% CI] | adult (id=103) [95% CI] | old (id=5, no CI) |
|---|---|---|---|---|---|
| clean_128 | `flip_tta` | +1.37 | +0.94 [+0.76, +1.14] | +1.03 [+0.51, +1.58] | +1.63 |
| clean_128 | `multi_query` | +9.28 | +4.88 [+4.33, +5.46] | +4.66 [+3.33, +6.10] | +5.95 |
| clean_128 | `ensemble` | -6.98 | -6.46 [-7.39, -5.50] | -9.15 [-11.85, -6.46] | +1.01 |
| clean_128 | `k_reciprocal` | +28.58 | +14.30 [+13.41, +15.24] | +12.62 [+10.31, +15.18] | +20.67 |
| gray_64 | `flip_tta` | +1.52 | +1.21 [+1.00, +1.44] | +1.84 [+1.24, +2.50] | +2.50 |
| gray_64 | `multi_query` | +7.74 | +2.96 [+2.46, +3.45] | +3.46 [+2.37, +4.64] | +0.21 |
| gray_64 | `ensemble` | -9.44 | -8.08 [-9.12, -7.01] | -9.38 [-12.23, -6.57] | -4.06 |
| gray_64 | `k_reciprocal` | +42.76 | +16.70 [+15.44, +18.03] | +18.36 [+15.10, +21.82] | +11.95 |
| gray_64 | `confirmed_expansion` | +20.37 | +19.61 [+18.54, +20.67] | +17.75 [+15.26, +20.48] | +13.82 |
| gray_64 | `expansion_unseen_camera` | +20.75 | +17.16 [+16.11, +18.22] | +14.68 [+12.11, +17.31] | +14.04 |
| dim_gray_48 | `flip_tta` | +1.46 | +0.39 [+0.25, +0.51] | +0.54 [+0.15, +0.96] | +0.98 |
| dim_gray_48 | `multi_query` | -0.45 | +0.42 [+0.25, +0.59] | +0.32 [-0.01, +0.64] | -0.94 |
| dim_gray_48 | `ensemble` | -3.06 | -5.99 [-6.67, -5.28] | -8.53 [-11.52, -6.02] | -4.52 |
| dim_gray_48 | `k_reciprocal` | +3.09 | +0.90 [+0.57, +1.24] | +1.08 [+0.30, +2.04] | +1.38 |
| dim_gray_48 | `confirmed_expansion` | +5.82 | +6.76 [+6.10, +7.46] | +6.13 [+4.66, +7.78] | +6.57 |
| dim_gray_48 | `expansion_unseen_camera` | +3.12 | +4.16 [+3.57, +4.78] | +3.93 [+2.78, +5.17] | +5.20 |

### Clothing-colour accuracy and confident wrong rate by age (supplement `PLAN.colour-age.md`)

The frozen colour-age supplement (`colour_age.py`, SHA-256 `b5cb4a40b0ad9f2d570809e56e3b1a8361c057ddec2f2d5618776c69829ed40d`) re-ran both models across all 20 cells and matched the original all-age accuracy and confident-wrong rates with **0.0000 pp maximum difference** across all 80 model-cell-side combinations. Upper counts: `young` = 30 crops (2 IDs), `teenager` = 10,557 (589 IDs), `adult` = 1,298 (85 IDs), `old` = 81 (5 IDs). Lower counts: `young` = 30 (2 IDs), `teenager` = 10,707 (602 IDs), `adult` = 1,517 (98 IDs), `old` = 73 (4 IDs).

| Model | Side | Cell | young (id=2, no CI) acc / CW | teenager acc [95% CI] / CW | adult acc [95% CI] / CW | old (id<=5, no CI) acc / CW |
|---|---|---|---|---|---|---|
| CLIP ViT-B/16 | upper | clean_128 | 16.7% / 16.7% | 50.39 [47.24, 53.51] / 11.9% | 48.46 [40.33, 56.81] / 9.9% | 12.3% / 50.6% |
| CLIP ViT-B/16 | upper | dim_128 | 0.0% / 36.7% | 51.68 [48.61, 54.94] / 13.6% | 44.84 [36.25, 53.93] / 16.3% | 32.1% / 38.3% |
| CLIP ViT-B/16 | upper | dim_48 | 0.0% / 63.3% | 28.44 [25.42, 31.71] / 41.5% | 24.50 [17.35, 32.59] / 49.8% | 11.1% / 59.3% |
| CLIP ViT-B/16 | upper | gray_64 | 30.0% / 36.7% | 24.65 [21.55, 27.74] / 24.5% | 25.65 [17.80, 34.69] / 27.6% | 4.9% / 39.5% |
| CLIP ViT-B/16 | upper | dim_gray_48 | 0.0% / 83.3% | 15.78 [12.59, 18.94] / 78.0% | 10.32 [4.76, 17.30] / 86.4% | 0.0% / 96.3% |
| CLIP ViT-B/16 | lower | clean_128 | 6.7% / 13.3% | 24.82 [22.01, 27.58] / 23.1% | 45.55 [37.13, 53.28] / 16.8% | 6.8% / 41.1% |
| CLIP ViT-B/16 | lower | dim_128 | 0.0% / 6.7% | 26.37 [23.41, 29.37] / 23.5% | 50.16 [42.24, 57.84] / 14.8% | 0.0% / 35.6% |
| CLIP ViT-B/16 | lower | dim_48 | 0.0% / 53.3% | 31.76 [28.10, 35.43] / 25.8% | 54.91 [45.06, 64.09] / 17.7% | 0.0% / 45.2% |
| CLIP ViT-B/16 | lower | gray_64 | 3.3% / 10.0% | 32.87 [29.07, 36.62] / 4.1% | 67.11 [57.85, 76.02] / 3.7% | 1.4% / 8.2% |
| CLIP ViT-B/16 | lower | dim_gray_48 | 0.0% / 93.3% | 37.86 [33.42, 42.43] / 59.9% | 66.64 [55.68, 77.33] / 33.0% | 0.0% / 100.0% |
| SigLIP 2 Base | upper | clean_128 | 76.7% / 20.0% | 70.00 [67.30, 72.62] / 18.2% | 67.64 [58.04, 76.63] / 19.6% | 43.2% / 45.7% |
| SigLIP 2 Base | upper | dim_128 | 30.0% / 46.7% | 59.50 [56.17, 62.74] / 29.2% | 53.62 [43.83, 62.81] / 33.4% | 33.3% / 46.9% |
| SigLIP 2 Base | upper | dim_48 | 0.0% / 66.7% | 26.86 [23.77, 30.30] / 56.3% | 22.19 [15.30, 30.33] / 65.4% | 7.4% / 72.8% |
| SigLIP 2 Base | upper | gray_64 | 76.7% / 6.7% | 45.00 [41.43, 48.66] / 13.1% | 42.68 [31.89, 53.55] / 16.6% | 19.8% / 21.0% |
| SigLIP 2 Base | upper | dim_gray_48 | 0.0% / 96.7% | 15.44 [12.26, 18.62] / 82.4% | 9.94 [4.30, 17.19] / 88.5% | 0.0% / 98.8% |
| SigLIP 2 Base | lower | clean_128 | 26.7% / 43.3% | 22.83 [20.03, 25.73] / 41.4% | 21.62 [15.49, 28.48] / 35.6% | 9.6% / 68.5% |
| SigLIP 2 Base | lower | dim_128 | 23.3% / 30.0% | 25.39 [22.49, 28.45] / 38.7% | 32.23 [26.09, 39.65] / 31.2% | 8.2% / 52.1% |
| SigLIP 2 Base | lower | dim_48 | 23.3% / 13.3% | 27.10 [24.00, 30.42] / 15.6% | 47.53 [39.93, 55.61] / 10.6% | 2.7% / 19.2% |
| SigLIP 2 Base | lower | gray_64 | 26.7% / 46.7% | 27.93 [24.86, 31.21] / 9.6% | 26.63 [20.48, 34.45] / 9.6% | 24.7% / 15.1% |
| SigLIP 2 Base | lower | dim_gray_48 | 43.3% / 40.0% | 35.62 [31.78, 39.59] / 49.2% | 59.59 [50.15, 69.49] / 30.8% | 9.6% / 79.5% |

Teenager and adult strata closely tracked the all-age findings across retrieval, techniques, and clothing colour. Complete age tables for all 20 cells are in `bakeoff.csv`, `paired_models.csv`, `techniques.csv`, and `clothing_colour_age.csv`.

## 7. Integrity checks, alarms, resource usage, and provenance

### State-dict verification and pixel-transform sanity checks

| Model | Matched keys | Missing keys | Shape mismatches | Ignored training/non-inference keys | Weight SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|
| SOLIDER Swin-Small | 373 | 0 | 0 | 6 | `5d65814904b9c811...` |
| PersonViT ViT-S/16 | 158 | 0 | 0 | 0 | `a0189f94e9ba0ad6...` |
| TransReID-SSL ViT-S/16 | 174 | 0 | 0 | 6 | `fde61defd5e32645...` |
| CLIP-ReID ViT-B/16 | 162 | 0 | 0 | 153 | `9974ef57c418e8c8...` |
| CLIP ViT-B/16 (colour) | 302 | 0 | 0 | 3 | `5806e77cd80f8b59...` |
| SigLIP 2 Base (colour) | 408 | 0 | 0 | 0 | `612923381c76ec5a...` |

Gallery pixel stats at 128 px (verified across all models): `clean_128` mean RGB `[0.4171, 0.3907, 0.3814]`, luma `0.3975`, chroma `0.0665`; `dim_128` mean RGB `[0.0984, 0.0876, 0.0840]`, luma `0.0904`, chroma `0.0437`; `gray_128` mean RGB `[0.3975, 0.3975, 0.3975]`, luma `0.3975`, chroma `0.0000`; `nir_proxy_128` mean RGB `[0.4171, 0.4171, 0.4171]`, luma `0.4171`, chroma `0.0000`; `dim_gray_128` mean RGB `[0.0904, 0.0904, 0.0904]`, luma `0.0904`, chroma `0.0000`. No greyscale colour cell exceeded 90% accuracy (maximum was 45.9% for SigLIP 2 upper on `gray_128`).

### Alarms triggered, audits, and recovery notes

1. **SOLIDER clean validation mAP > 85 alarm (`PLAN.revision-1.md`):** On the 100-ID / 789-crop validation gallery, SOLIDER scored 85.89 mAP on `clean_128`, stopping the original evaluator before any test scoring. Keeping the exact same 357 queries and adding the remaining 651 Market train identities as distractors (12,131 crops, 751 IDs) dropped mAP to 57.50 (see `logs/solider_validation_alarm.log`). The MSMT17 checkpoint had 1,041 classifier classes and 373/373 backbone keys. Revision 1 scoped the >85 alarm to the full 15,913-crop test gallery, froze `bakeoff_v2.py`, and re-ran validation in a clean directory. On test, the highest clean mAP was 71.22 (SOLIDER).
2. **Confirmed-sighting expansion >20 pp alarm and independent NumPy audit:** Validation expansion gain crossed 20 pp (+21.30254 mAP). An independent NumPy ranker reproduced +21.30250 mAP on validation (`logs/expansion_validation_alarm.log`). On test, `audit.json` logged 60 all-age gain rows above +20 pp (59 from confirmed-sighting expansion rank-1 or confirmed-only mAP, plus 1 from `k_reciprocal` mAP on `dim_128` at +20.14 pp) and 242 age-stratum rows. `audit_expansion.py` independently re-ranked 3,072 fixed test rows (96 queries x 16 night cells x 2 exclusion rules) in CPU NumPy: **0 confirmed-rank mismatches** and **0 rank-1 mismatches**. Twenty rows (0.65%) differed in AP by more than 0.0005 (max 0.0208 on `dim_32`, swapping ranks 3 and 4 across a 6e-7 cosine-similarity gap due to CUDA cuBLAS vs CPU OpenBLAS float32 accumulation order). Mean signed gain difference across all 3,072 rows was **-0.00087 percentage points** (`expansion_audit.json`).
3. **Table exporter float32/float64 recovery:** The first `export_tables.py` run wrote `bakeoff.csv` and `paired_models.csv`, then stopped on four `techniques` cells because float32 mean accumulation in `metrics.py` differed from float64 CSV re-aggregation by up to `0.000121 pp` (threshold `0.0001`). Per the no-overwrite rule, all original files were preserved and a frozen recovery script `export_tables_v2.py` wrote complete verified tables (`bakeoff.csv`, `paired_models.csv`, `techniques.csv`, `clothing_colour.csv`, `clothing_colour_age.csv`, and `audit.json`) into `/dev/shm/last-seen-hack/bakeoff/results/revision-1/tables_v2/`. All 646,656 per-query rows across the four models and techniques verified within `0.000121 pp`.
4. **Pod storage and cache notes:** `/workspace` rejected a 22-byte write with `Disk quota exceeded`, so under the owner's exception all bake-off files were kept in `/dev/shm/last-seen-hack/bakeoff/`. Final size: **5,418,983,791 bytes (5.42 GB)**, under the 6 GB budget, with **25 GiB free** on `/dev/shm` (above the 20 GiB reserve). An early `gdown` call by the prior agent touched an existing cookie cache outside the bake-off folder; the owner was informed and `gdown` was not used again.

### Peak allocated GPU memory (cap: 1.5 GB = 1,610,612,736 bytes via `set_per_process_memory_fraction(1.5/46.0)`)

| Run | Peak allocated GPU bytes | Peak MiB |
|---|---:|---:|
| `baseline_gate` | 440,793,600 | 420.4 |
| `selection` | 16,325,120 | 15.6 |
| `validation_solider_s` | 523,464,704 | 499.2 |
| `solider_s` | 542,339,072 | 517.2 |
| `validation_personvit_s` | 225,496,576 | 215.1 |
| `personvit_s` | 230,573,056 | 219.9 |
| `validation_transreid_ssl_s` | 431,116,288 | 411.1 |
| `transreid_ssl_s` | 412,143,616 | 393.1 |
| `validation_clip_reid` | 472,349,184 | 450.5 |
| `clip_reid` | 465,959,424 | 444.4 |
| `techniques` | 188,806,656 | 180.1 |
| `clip_vit_b16` | 645,090,304 | 615.2 |
| `colour_age_clip_vit_b16` | 645,090,304 | 615.2 |
| `siglip2_base` | 603,250,176 | 575.3 |
| `colour_age_siglip2_base` | 603,250,176 | 575.3 |
| **Overall maximum** | **645,090,304** | **615.2** |

### Key file paths

- **Mac results and tables:** `/Volumes/Tashon/robotics/last-seen/results/bakeoff/` (`REPORT.md`, `research.md`, `weights.json`, `PLAN.md`, `PLAN.lock`, `PLAN.revision-1.md`, `PLAN.lock.revision-1`, `PLAN.colour-age.md`, `PLAN.lock.colour-age`, `baseline_gate.json`, `selection.json`, `data_report.json`, `validation_ids.json`, `test_primary_summary.json`, `test_{solider_s,personvit_s,transreid_ssl_s,clip_reid}.json`, matching `_queries.csv.gz`, `test_paired_models.json`, `test_techniques.json`, `test_techniques_queries.csv.gz`, `test_colour_{clip_vit_b16,siglip2_base}.json`, `test_colour_age_{clip_vit_b16,siglip2_base}.json`, `expansion_audit.json`, `audit.json`, `bakeoff.csv`, `paired_models.csv`, `techniques.csv`, `clothing_colour.csv`, `clothing_colour_age.csv`, and `logs/`).
- **Mac scripts:** `/Volumes/Tashon/robotics/last-seen/perception/bakeoff/` (`bakeoff.py`, `bakeoff_v2.py`, `colour_age.py`, `encoders_v2.py`, `market.py`, `metrics.py`, `reference_common.py`, `primary_summary.py`, `audit_expansion.py`, `export_tables.py`, `export_tables_v2.py`).
- **RunPod working directory:** `/dev/shm/last-seen-hack/bakeoff/` (locked plans, `code/`, `results/revision-1/`, `results/revision-1/tables_v2/`, `logs/`, `features/`, `data/`, `weights/`, `weights.json`). No weights, images, or feature arrays were transferred to the Mac.

## 8. Single weakness most likely to reverse a conclusion

Every night and infrared comparison in this bake-off uses visible-light image proxies (luminance grayscale, replicated red channel, and synthetic gamma darkening with noise and blur) applied to daytime campus crops of mostly teen and adult pedestrians from Market-1501. Real 850 nm near-infrared CCTV changes garment contrast according to fabric dye reflectance rather than visible luminance, adds motion blur and specular glare, and involves small children whose proportions differ from university students. A model that wins on visible-light grayscale proxies (SOLIDER Swin-Small here) could lose its margin or change rank against a cross-modality infrared matcher or an alternative backbone on real night-time infrared footage of children. Until tested on real RGB-to-NIR identity data with children, the measured proxy curves should be treated as upper-bound guidance, and infrared likelihood ratios should remain tightly capped as specified in `BUILD_SPEC.md` section 5 (P5).
