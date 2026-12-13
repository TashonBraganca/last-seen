# Re-ID results (P3, P4, P5)

eval_reid.py sha256 `1579a395e7f7c5678b7a5e084faf604a1a0c828408ff515478265d3eee4c8b02`, common.py sha256 `0a3eba50c66659874e78762ca495ae47b20ed42f42d987538a3a7e50ad78bb7e`

## P3: CLIP-ReID MSMT17, zero-shot on Market-1501 (cross-domain)

Query: clean native crop (n=3368 queries, 750 IDs). Gallery: 15913 images under each condition. Cells: mAP / rank-1. gray, nir_proxy, dim_gray, dim_nir are PROXIES for infrared, not infrared.

| condition | gallery luma | 24 px | 32 px | 48 px | 64 px | 96 px | 128 px |
|---|---|---|---|---|---|---|---|
| clean | 0.398 | 23.4 / 47.4 | 33.6 / 61.7 | 42.5 / 70.7 | 48.0 / 74.6 | 49.0 / 74.5 | 50.3 / 75.3 |
| dim | 0.090 | 3.0 / 6.2 | 6.2 / 14.1 | 11.5 / 26.9 | 19.1 / 39.5 | 27.4 / 51.5 | 36.2 / 62.0 |
| dim_strong | 0.042 | 0.7 / 1.5 | 1.1 / 2.4 | 1.9 / 5.1 | 3.6 / 9.8 | 8.8 / 21.9 | 16.4 / 35.5 |
| gray | 0.398 | 2.8 / 6.3 | 6.2 / 14.2 | 12.0 / 27.2 | 18.4 / 38.2 | 20.2 / 41.3 | 23.1 / 44.9 |
| nir_proxy | 0.417 | 2.4 / 5.5 | 5.5 / 12.9 | 10.3 / 23.5 | 16.0 / 34.0 | 17.6 / 37.0 | 20.4 / 40.4 |
| dim_gray | 0.090 | 0.6 / 1.1 | 1.2 / 2.5 | 2.4 / 5.4 | 4.7 / 10.9 | 7.3 / 17.8 | 12.2 / 27.7 |
| dim_nir | 0.098 | 0.5 / 1.1 | 0.9 / 2.1 | 1.5 / 3.9 | 3.0 / 7.9 | 5.1 / 13.4 | 9.1 / 21.1 |

Query mean luma 0.395. Peak GPU 1.69 GB, wall 376.0 s.

## P4: night-augmented fine-tune, B minus A (2 seeds per arm, final epoch)

Primary cell mean(dim_gray_48, dim_gray_64): **B - A = +26.44 mAP, 95% CI [25.34, 27.54]**. Clean 128 px: -1.07. Rule: adopt B iff dmap>=2 and CI excludes 0 and clean128 dmap>=-1. **Kill rule fired: True** (adopt B: False).
Alarms: max B - A 45.0 (over 15: True); A/B identical anywhere: False.
CI: bootstrap over the 750 query identities, 2000 reps; per-query AP averaged over seeds within arm.

| cell | base mAP | A mAP | B mAP | B - A | 95% CI | seed 1 | seed 2 | A rank-1 | B rank-1 |
|---|---|---|---|---|---|---|---|---|---|
| clean_32 | 33.6 | 79.3 | 76.4 | -2.93 | [-3.60, -2.28] | -3.10 | -2.76 | 90.6 | 89.9 |
| clean_48 | 42.5 | 84.8 | 83.2 | -1.53 | [-2.06, -1.00] | -1.47 | -1.58 | 93.1 | 93.1 |
| clean_64 | 48.0 | 87.1 | 86.0 | -1.10 | [-1.62, -0.61] | -1.07 | -1.13 | 93.8 | 93.9 |
| clean_128 | 50.3 | 88.1 | 87.0 | -1.07 | [-1.56, -0.61] | -1.04 | -1.11 | 94.1 | 94.2 |
| dim_32 | 6.2 | 15.5 | 33.1 | +17.61 | [16.44, 18.82] | +18.18 | +17.03 | 30.8 | 57.6 |
| dim_48 | 11.5 | 29.7 | 58.0 | +28.27 | [26.90, 29.67] | +29.14 | +27.40 | 50.4 | 79.2 |
| dim_64 | 19.1 | 44.5 | 73.2 | +28.66 | [27.27, 30.03] | +29.87 | +27.45 | 66.9 | 89.1 |
| dim_128 | 36.2 | 65.5 | 83.8 | +18.33 | [17.18, 19.48] | +19.54 | +17.11 | 83.0 | 93.3 |
| dim_strong_32 | 1.1 | 2.7 | 7.4 | +4.70 | [4.24, 5.19] | +5.15 | +4.26 | 7.0 | 19.6 |
| dim_strong_48 | 1.9 | 6.4 | 19.7 | +13.23 | [12.25, 14.28] | +13.75 | +12.71 | 14.8 | 40.3 |
| dim_strong_64 | 3.6 | 12.2 | 38.8 | +26.64 | [25.42, 27.99] | +27.09 | +26.20 | 27.0 | 64.6 |
| dim_strong_128 | 16.4 | 33.9 | 74.2 | +40.24 | [38.73, 41.73] | +41.69 | +38.79 | 56.1 | 90.2 |
| gray_32 | 6.2 | 21.9 | 43.6 | +21.76 | [20.43, 23.08] | +20.81 | +22.71 | 40.1 | 69.2 |
| gray_48 | 12.0 | 31.8 | 61.7 | +29.85 | [28.31, 31.37] | +29.07 | +30.64 | 51.4 | 83.0 |
| gray_64 | 18.4 | 38.0 | 70.4 | +32.48 | [30.73, 34.19] | +31.79 | +33.18 | 56.1 | 87.8 |
| gray_128 | 23.1 | 39.9 | 74.1 | +34.20 | [32.45, 35.97] | +33.84 | +34.56 | 57.7 | 89.5 |
| nir_proxy_32 | 5.5 | 19.2 | 35.7 | +16.47 | [15.26, 17.67] | +15.66 | +17.27 | 36.6 | 59.7 |
| nir_proxy_48 | 10.3 | 28.9 | 53.9 | +25.03 | [23.62, 26.33] | +24.34 | +25.72 | 48.6 | 76.6 |
| nir_proxy_64 | 16.0 | 35.8 | 65.0 | +29.13 | [27.63, 30.58] | +28.46 | +29.80 | 54.8 | 84.5 |
| nir_proxy_128 | 20.4 | 38.5 | 70.3 | +31.77 | [30.18, 33.34] | +31.33 | +32.22 | 56.2 | 87.5 |
| dim_gray_32 | 1.2 | 2.3 | 8.5 | +6.13 | [5.53, 6.71] | +6.39 | +5.86 | 5.7 | 19.5 |
| dim_gray_48 | 2.4 | 5.5 | 23.8 | +18.28 | [17.23, 19.34] | +18.69 | +17.86 | 12.7 | 47.0 |
| dim_gray_64 | 4.7 | 10.1 | 44.7 | +34.61 | [33.31, 35.96] | +35.17 | +34.04 | 21.2 | 71.1 |
| dim_gray_128 | 12.2 | 22.3 | 67.3 | +44.97 | [43.60, 46.47] | +45.55 | +44.39 | 39.7 | 86.1 |
| dim_nir_32 | 0.9 | 2.0 | 3.9 | +1.91 | [1.58, 2.26] | +2.09 | +1.72 | 5.2 | 9.6 |
| dim_nir_48 | 1.5 | 3.9 | 11.3 | +7.36 | [6.67, 8.15] | +7.43 | +7.30 | 9.2 | 24.0 |
| dim_nir_64 | 3.0 | 7.3 | 28.0 | +20.74 | [19.61, 21.94] | +20.77 | +20.71 | 15.8 | 51.4 |
| dim_nir_128 | 9.1 | 19.0 | 58.1 | +39.18 | [37.88, 40.48] | +39.49 | +38.86 | 34.5 | 81.3 |

## Post-hoc: corruptions B never saw in training (PLAN Revision 3)

| cell | base mAP | A mAP | B mAP | B - A | 95% CI |
|---|---|---|---|---|---|
| heldout_sodium_48 | 0.9 | 3.8 | 6.6 | +2.78 | [2.17, 3.39] |
| heldout_sodium_64 | 1.8 | 9.0 | 16.8 | +7.82 | [6.84, 8.82] |
| heldout_sodium_128 | 13.6 | 31.7 | 53.2 | +21.51 | [19.95, 23.18] |
| heldout_ir_illum_48 | 0.5 | 0.8 | 0.6 | -0.23 | [-0.37, -0.11] |
| heldout_ir_illum_64 | 1.1 | 1.8 | 2.1 | +0.27 | [0.01, 0.50] |
| heldout_ir_illum_128 | 6.4 | 9.1 | 24.5 | +15.36 | [14.36, 16.36] |
| heldout_dim_gain_48 | 14.0 | 32.9 | 60.8 | +27.94 | [26.73, 29.21] |
| heldout_dim_gain_64 | 21.9 | 44.5 | 72.7 | +28.18 | [26.82, 29.49] |
| heldout_dim_gain_128 | 32.1 | 58.9 | 80.9 | +22.00 | [20.70, 23.30] |

Mean B - A over held-out cells at 48-64 px: **+11.13 mAP [10.65, 11.61]**. Pre-set rule verdict: **B gain survives on unseen night corruptions**.

## P5 model selection on Market-TRAIN validation IDs (never test)

100 IDs, 413 queries, 1181 gallery. Criterion: mean mAP over 7 conditions x heights 32,64,128.

| model | val score | clean_64 | dim_64 | dim_gray_64 | dim_nir_64 |
|---|---|---|---|---|---|
| base | 31.21 | 68.7 | 42.0 | 14.0 | 11.0 |
| A_s1 | 53.71 | 96.3 | 74.9 | 28.9 | 23.6 |
| A_s2 | 54.30 | 96.3 | 76.3 | 30.8 | 25.0 |
| B_s1 | 73.04 | 95.6 | 89.6 | 72.2 | 53.7 |
| B_s2 | 73.11 | 95.7 | 90.0 | 71.8 | 55.2 |

Selected: **B_s2**.

## Cross-modality (rank-1 %, 95% CI)

LLVIP infrared is thermal (LWIR), physically different from NIR CCTV. LLVIP same-instant = query visible crop, gallery thermal crop of the same box at the same instant plus certain impostors (other people in that frame, all other sequences): an optimistic upper bound. The LLVIP different-moment test was dropped: IoU-linked pairs were often different people. Market proxy cells: standard protocol.

| model | LLVIP same-instant (n) | LLVIP CI by query | CI by sequence | Market gray_64 | Market nir_proxy_64 | Market gray_128 | Market nir_proxy_128 |
|---|---|---|---|---|---|---|---|
| CLIP-ReID base | 0.42 (5262) | [0.25, 0.61] | [0.22, 0.57] | 38.2 [35.9, 40.7] | 34.0 [31.6, 36.3] | 44.9 [42.5, 47.3] | 40.4 [37.9, 42.7] |
| CLIP-ReID A_s1 | 0.08 (5262) | [0.02, 0.17] | [0.0, 0.21] | 57.7 [55.0, 60.3] | 55.8 [53.1, 58.3] | 58.3 [55.6, 60.9] | 56.9 [54.1, 59.5] |
| CLIP-ReID B_s1 | 0.30 (5262) | [0.15, 0.48] | [0.04, 0.69] | 88.0 [86.6, 89.4] | 84.0 [82.3, 85.6] | 89.5 [88.2, 90.7] | 87.4 [85.9, 88.8] |
| AGW (SYSU-MM01) | 1.31 (5262) | [1.01, 1.62] | [0.21, 2.35] | 28.2 [26.7, 29.7] | 30.1 [28.6, 31.7] | 30.3 [28.9, 31.9] | 31.5 [29.9, 33.1] |

AGW load: {'ckpt': '/dev/shm/last-seen-hack/reid/weights/agw/sysu_awg_p4_n8_lr_0.1_seed_0.t', 'ckpt_sha256': '4219bbb07c5b486c1075b46b9a3638d80afc42ec32187120e1eada07bd1dd5f4', 'n_matched': 1025, 'n_missing': 0, 'n_unexpected': 0, 'ckpt_epoch': 26}. AGW Market cells: market_clean_128: r1 74.6 mAP 48.9, market_clean_64: r1 74.5 mAP 46.5, market_gray_128: r1 30.3 mAP 14.1, market_gray_64: r1 28.2 mAP 12.9, market_nir_proxy_128: r1 31.5 mAP 14.9, market_nir_proxy_64: r1 30.1 mAP 13.4, market_dim_nir_64: r1 7.2 mAP 2.9, market_dim_gray_64: r1 8.8 mAP 3.3

## P5: conformal lists (alpha 0.1) and p_recognise, model B_s2

Mean list size on held-out half of IDs (gallery ~15.9k), coverage in brackets.

| regime | 24 px | 32 px | 48 px | 64 px | 96 px | 128 px |
|---|---|---|---|---|---|---|
| day | 20 (0.92) | 12 (0.92) | 9 (0.91) | 9 (0.90) | 9 (0.90) | 10 (0.91) |
| dusk | 446 (0.92) | 65 (0.91) | 15 (0.92) | 11 (0.91) | 8 (0.89) | 9 (0.91) |
| night_colour | 2946 (0.89) | 1034 (0.90) | 175 (0.87) | 31 (0.91) | 10 (0.89) | 9 (0.91) |
| infrared | 3221 (0.92) | 1369 (0.91) | 277 (0.92) | 64 (0.94) | 23 (0.91) | 17 (0.92) |

p_recognise (rank-1, PROXY for a reviewer recognising the child), 95% CI by identity:

| regime | bin 0-32 | bin 32-48 | bin 48-64 | bin 64-96 | bin 96-128 | bin 128-10000 |
|---|---|---|---|---|---|---|
| day | 0.817 [0.797, 0.837] | 0.900 [0.887, 0.913] | 0.931 [0.919, 0.942] | 0.937 [0.926, 0.947] | 0.938 [0.927, 0.949] | 0.942 [0.931, 0.952] |
| dusk | 0.315 [0.290, 0.340] | 0.574 [0.548, 0.600] | 0.795 [0.776, 0.815] | 0.890 [0.876, 0.904] | 0.924 [0.912, 0.935] | 0.934 [0.923, 0.945] |
| night_colour | 0.090 [0.074, 0.106] | 0.186 [0.165, 0.208] | 0.389 [0.363, 0.416] | 0.639 [0.614, 0.665] | 0.845 [0.828, 0.863] | 0.902 [0.889, 0.916] |
| infrared | 0.034 [0.025, 0.043] | 0.094 [0.079, 0.110] | 0.245 [0.223, 0.268] | 0.517 [0.493, 0.542] | 0.711 [0.688, 0.732] | 0.816 [0.798, 0.833] |

## Age slice (Market attribute labels; "teenager" here = university students, not children)

| cell | age | n IDs | n queries | base rank-1 | chosen-arm rank-1 |
|---|---|---|---|---|---|
| clean_128 | young | 2 | 9 | 88.88888888888889 (point only) | too few IDs |
| clean_128 | teenager | 640 | 2907 | 75.7 [73.74049248001533, 77.57343945967963] | 94.1 [92.86189988290397, 95.23078783690394] |
| clean_128 | adult | 103 | 427 | 71.9 [66.66469194312796, 76.8713930401826] | 94.0 [91.1757669575007, 96.41223730442853] |
| clean_128 | old | 5 | 25 | 80.0 (point only) | too few IDs |
| clean_64 | young | 2 | 9 | 77.77777777777779 (point only) | too few IDs |
| clean_64 | teenager | 640 | 2907 | 75.4 [73.20916351399099, 77.31122349139615] | 93.8 [92.4718530068171, 94.87974561064001] |
| clean_64 | adult | 103 | 427 | 68.6 [62.997658079625296, 74.04105749450682] | 93.9 [91.11092342342342, 96.4205295282085] |
| clean_64 | old | 5 | 25 | 80.0 (point only) | too few IDs |
| dim_64 | young | 2 | 9 | 44.44444444444444 (point only) | too few IDs |
| dim_64 | teenager | 640 | 2907 | 40.8 [38.13242104324035, 43.31205024369537] | 68.5 [65.93438706777488, 71.04414153238204] |
| dim_64 | adult | 103 | 427 | 31.4 [24.94060333680799, 37.64254073722512] | 56.9 [49.54302981466559, 64.09120046620046] |
| dim_64 | old | 5 | 25 | 28.000000000000004 (point only) | too few IDs |
| dim_gray_64 | young | 2 | 9 | 44.44444444444444 (point only) | too few IDs |
| dim_gray_64 | teenager | 640 | 2907 | 10.6 [8.90032146458987, 12.279488653083753] | 21.2 [18.834485321455205, 23.652033196231148] |
| dim_gray_64 | adult | 103 | 427 | 11.9 [7.578999940366152, 16.94127474378773] | 21.0 [15.281088698723174, 26.978461945031707] |
| dim_gray_64 | old | 5 | 25 | 16.0 (point only) | too few IDs |
| dim_nir_64 | young | 2 | 9 | 22.22222222222222 (point only) | too few IDs |
| dim_nir_64 | teenager | 640 | 2907 | 7.7 [6.363534797962436, 9.113167714301063] | 15.8 [13.65781381446826, 17.795205479452054] |
| dim_nir_64 | adult | 103 | 427 | 7.7 [3.781620077399638, 12.820945945945942] | 15.7 [10.772425410112888, 21.313705309367283] |
| dim_nir_64 | old | 5 | 25 | 20.0 (point only) | too few IDs |
