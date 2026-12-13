# Query-Side Night and Infrared Matching Report (query_exp)

## 1. Verdict (Answer First)

**Verdict: Kill covariance weighting (A4 and A5). Keep A3 (32-view simulated night/NIR query mean plus unlabeled gallery centering). Close the SOLIDER-S gate.**

On frozen MSMT17 CLIP-ReID across the four locked Market-1501 decision cells (`dim_gray_48`, `dim_gray_64`, `dim_nir_48`, `dim_nir_64`; 3,368 queries, 750 unseen identities, 15,913 gallery crops):

- `A3` more than doubled baseline mAP and added 17.15 percentage points at ten review slots: `B0` 2.95 mAP / 23.97% Hit@10 -> `A1` (single resized grayscale) 4.76 mAP / 35.10% Hit@10 -> `A2` (32-view mean) 5.70 mAP / 39.69% Hit@10 -> `A3` (centered 32-view mean) **6.23 mAP / 41.11% Hit@10** (`A3 - B0`: +3.28 mAP [95% CI +2.93, +3.67], +17.15 pp Hit@10 [+15.45, +18.88]; `A3 - A1`: +1.47 mAP [+1.18, +1.77], +6.01 pp Hit@10 [+4.57, +7.49]).
- Shared covariance weighting (`A4`) beat `A3` consistently with positive paired intervals, but missed our pre-committed +1.50 mAP survival bar:
  - `A4_rank_k` (`k=16, lam=1000`): **7.06 mAP / 43.91% Hit@10**, gain over `A3` = **+0.83 mAP** [+0.73, +0.93] and **+2.79 pp Hit@10** [+2.30, +3.33].
  - `A4_full` (`lam=1000`): **7.04 mAP / 43.90% Hit@10**, gain over `A3` = **+0.81 mAP** [+0.73, +0.90] and **+2.78 pp Hit@10** [+2.34, +3.24].
- Query-specific covariance weighting (`A5`, `k=31, lam=1000`) failed both the +1.50 mAP bar and the shared-covariance control: **6.37 mAP / 41.17% Hit@10**, gain over `A3` = **+0.14 mAP** [+0.05, +0.24] and **+0.05 pp Hit@10** [-0.51, +0.64]. It trailed `A4_rank_k` by **-0.68 mAP** [-0.82, -0.56] and **-2.74 pp Hit@10** [-3.39, -2.09].
- Under the locked plan (`PLAN.md`, sha256 `eacd608a7c0bb9e2f60e5e11969d760a28e0cdd98d213366ec021407c4a0653d`, locked 2026-12-13 03:58:11 IST), weighting survives only if `Delta mAP >= +1.50` over `A3` with a 95% paired CI above 0 and positive Hit@10 gain. Neither `A4` nor `A5` cleared +1.50 mAP, so we keep `A3`, report the null for weighting, and do not run SOLIDER-S.

## 2. Baseline Reproduction Gate

Before running any experimental arm on test, we reproduced the frozen MSMT17 CLIP-ReID evaluator (`MSMT17_clipreid_ViT-B-16_60.pth`, sha256 `9974ef57c418e8c88e59581f66f3f53fbe02f879311f7438009f84fd150b1c63`; `ViT-B-16.pt`, sha256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`; 162 matched image-branch keys, 0 missing) on Market-1501 `clean_128`:

| Metric | Reference (Pod) | Reproduced (A100) | Abs Diff | Gate (<= 0.50) |
| --- | ---: | ---: | ---: | --- |
| Rank-1 (%) | 75.33 | 75.33 | 0.00 | PASS |
| mAP (%) | 50.28 | 50.28 | 0.00 | PASS |
| Hit@10 (%) | n/a | 91.30 | n/a | n/a |

Peak GPU memory during baseline reproduction was 1.48 GB (31.2 s).

## 3. Validation Tuning (Market Train Only, Test Sealed)

Market `bounding_box_train` (751 IDs, 12,936 crops) was split into three identity-disjoint roles: `train_fit` (451 IDs; 1,794 balanced crops sampled at up to 4 per ID), `train_cal` (200 IDs), and `val_eval` (100 locked `val_ids` matching `validation_ids.json`, yielding 357 queries across 99 eligible IDs and 789 gallery crops).

Four-cell validation summary (`dim_gray_48`, `dim_gray_64`, `dim_nir_48`, `dim_nir_64`):
- `B0`: 12.34 mAP
- `A1`: 16.91 mAP
- `s_albedo` sweep on `A3`: `s_albedo=0.0` scored 20.35 mAP (A2 19.50, A3_hist 20.48) vs `s_albedo=0.35` at 20.33 mAP (A2 19.27, A3_hist 20.39). Selected `s_albedo = 0.0` and froze it for all arms A2 through A5.
- Hyperparameter grid selection (highest 4-cell validation mAP):
  - `A4_rank_k`: `k = 16`, `lam = 1000.0` (val 4-cell mAP 21.99, Hit@10 64.64%)
  - `A4_full`: `lam = 1000.0` (val 4-cell mAP 21.82, Hit@10 64.01%)
  - `A5`: `k = 31`, `lam = 1000.0` (val 4-cell mAP 20.53, Hit@10 63.31%)
- Shuffle null check on `val_eval` (`dim_gray_48`): shuffled query IDs dropped mAP to 2.27% (gate < 3.0%, PASS).

## 4. Sealed Market-1501 Test Results

All confidence intervals are paired 95% bootstrap intervals over the 750 query identities (2,000 draws, seed 413). For the 4-cell primary average, each query's metric is averaged across the four cells before resampling.

### 4.1 Four-Cell Primary Decision Average (`dim_gray_48`, `dim_gray_64`, `dim_nir_48`, `dim_nir_64`)

| Arm | Description | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] |
| --- | --- | --- | --- | --- |
| `B0` | Clean 128 px query | 7.33 [6.34, 8.38] | 2.95 [2.59, 3.38] | 23.97 [22.10, 25.91] |
| `A1` | Single height-matched grayscale query | 12.58 [11.39, 13.80] | 4.76 [4.32, 5.26] | 35.10 [33.14, 37.11] |
| `A2` | Mean of M=32 simulated night/NIR views | 15.45 [14.26, 16.72] | 5.70 [5.27, 6.21] | 39.69 [37.93, 41.53] |
| `A3` | A2 + unlabeled gallery centering (kept) | 16.69 [15.48, 18.01] | 6.23 [5.76, 6.79] | 41.11 [39.32, 42.99] |
| `A3_hist` | Sensitivity: train_fit historical gallery mean | 16.79 [15.56, 18.11] | 6.26 [5.79, 6.82] | 41.17 [39.37, 43.02] |
| `A4_rank_k` | A3 + global covariance (`k=16, lam=1000`) | 18.58 [17.28, 19.96] | 7.06 [6.52, 7.67] | 43.91 [42.03, 45.77] |
| `A4_full` | A3 + full-rank global covariance (`lam=1000`) | 18.68 [17.38, 20.09] | 7.04 [6.51, 7.66] | 43.90 [42.04, 45.78] |
| `A5` | A3 + query-specific covariance (`k=31, lam=1000`) | 17.33 [16.10, 18.67] | 6.37 [5.89, 6.92] | 41.17 [39.38, 42.95] |

### 4.2 Paired Deltas on the Four-Cell Primary Average

| Comparison | Delta Rank-1 (pp) [95% CI] | Delta mAP (pts) [95% CI] | Delta Hit@10 (pp) [95% CI] | Gate Status |
| --- | --- | --- | --- | --- |
| `A1 - B0` | +5.25 [+4.47, +6.05] | +1.81 [+1.60, +2.04] | +11.13 [+9.84, +12.44] | Positive |
| `A2 - A1` | +2.87 [+1.94, +3.82] | +0.94 [+0.67, +1.20] | +4.59 [+3.17, +5.99] | Positive |
| `A3 - A2` | +1.23 [+0.72, +1.75] | +0.53 [+0.42, +0.66] | +1.43 [+0.75, +2.09] | Positive |
| `A3 - A1` | +4.10 [+3.15, +5.08] | +1.47 [+1.18, +1.77] | +6.01 [+4.57, +7.49] | Positive |
| `A3 - B0` | +9.35 [+8.20, +10.55] | +3.28 [+2.93, +3.67] | +17.15 [+15.45, +18.88] | Positive |
| `A3_hist - A2` | +1.34 [+0.85, +1.83] | +0.56 [+0.45, +0.69] | +1.48 [+0.81, +2.14] | Matches A3 |
| `A4_rank_k - A3` | +1.89 [+1.46, +2.34] | +0.83 [+0.73, +0.93] | +2.79 [+2.30, +3.33] | FAIL (< +1.50 mAP) |
| `A4_full - A3` | +2.00 [+1.59, +2.41] | +0.81 [+0.73, +0.90] | +2.78 [+2.34, +3.24] | FAIL (< +1.50 mAP) |
| `A5 - A3` | +0.65 [+0.16, +1.12] | +0.14 [+0.05, +0.24] | +0.05 [-0.51, +0.64] | FAIL (< +1.50 mAP, H10 CI spans 0) |
| `A5 - A4_rank_k` | -1.25 [-1.77, -0.72] | -0.68 [-0.82, -0.56] | -2.74 [-3.39, -2.09] | FAIL (trails shared) |
| `A5 - A4_full` | -1.35 [-1.87, -0.87] | -0.67 [-0.80, -0.55] | -2.73 [-3.33, -2.12] | FAIL (trails shared) |

### 4.3 Per-Cell Breakdown (Decision Cells)

#### `dim_gray_48` (blind gallery stats: `est_h=48`, `luma=0.087`, `noise=0.016`)
| Arm | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] | Delta mAP vs A3 | Delta Hit@10 vs A3 |
| --- | --- | --- | --- | --- | --- |
| `B0` | 6.26 [5.07, 7.47] | 2.43 [2.10, 2.81] | 22.89 [20.80, 25.13] | -2.81 [-3.20, -2.44] | -15.83 [-18.30, -13.52] |
| `A1` | 10.72 [9.38, 12.15] | 4.02 [3.61, 4.49] | 33.61 [31.40, 35.97] | -1.22 [-1.56, -0.87] | -5.11 [-7.26, -3.05] |
| `A2` | 13.21 [11.87, 14.59] | 4.57 [4.15, 5.03] | 35.78 [33.63, 37.90] | -0.66 [-0.83, -0.51] | -2.94 [-4.23, -1.70] |
| `A3` | 15.14 [13.71, 16.70] | 5.24 [4.78, 5.75] | 38.72 [36.65, 40.88] | 0.00 | 0.00 |
| `A3_hist` | 15.14 [13.70, 16.70] | 5.26 [4.80, 5.77] | 38.87 [36.75, 41.02] | +0.02 | +0.15 |
| `A4_rank_k` | 16.63 [15.09, 18.23] | 6.04 [5.54, 6.61] | 41.48 [39.39, 43.61] | +0.81 [+0.70, +0.92] | +2.76 [+1.81, +3.78] |
| `A4_full` | 16.75 [15.22, 18.34] | 6.04 [5.54, 6.61] | 41.66 [39.59, 43.79] | +0.81 [+0.72, +0.91] | +2.94 [+2.08, +3.78] |
| `A5` | 14.52 [13.11, 16.00] | 5.11 [4.65, 5.60] | 37.68 [35.57, 39.81] | -0.12 [-0.26, +0.00] | -1.04 [-2.08, +0.06] |

#### `dim_gray_64` (blind gallery stats: `est_h=64`, `luma=0.088`, `noise=0.016`)
| Arm | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] | Delta mAP vs A3 | Delta Hit@10 vs A3 |
| --- | --- | --- | --- | --- | --- |
| `B0` | 11.46 [9.89, 13.08] | 4.80 [4.24, 5.42] | 33.58 [31.20, 36.06] | -5.01 [-5.62, -4.43] | -20.64 [-23.14, -18.13] |
| `A1` | 20.28 [18.38, 22.20] | 7.86 [7.19, 8.62] | 49.08 [46.61, 51.50] | -1.94 [-2.40, -1.50] | -5.14 [-7.27, -3.03] |
| `A2` | 23.87 [22.09, 25.81] | 9.20 [8.52, 9.97] | 54.13 [51.98, 56.29] | -0.60 [-0.79, -0.43] | -0.09 [-1.22, +1.14] |
| `A3` | 25.30 [23.44, 27.26] | 9.80 [9.08, 10.62] | 54.22 [52.17, 56.33] | 0.00 | 0.00 |
| `A3_hist` | 25.33 [23.48, 27.27] | 9.86 [9.12, 10.68] | 54.31 [52.27, 56.37] | +0.06 | +0.09 |
| `A4_rank_k` | 27.49 [25.57, 29.54] | 10.92 [10.11, 11.81] | 56.15 [54.11, 58.18] | +1.12 [+0.98, +1.27] | +1.93 [+1.01, +2.93] |
| `A4_full` | 27.58 [25.64, 29.57] | 10.88 [10.09, 11.77] | 56.03 [53.96, 58.11] | +1.08 [+0.97, +1.21] | +1.81 [+1.04, +2.62] |
| `A5` | 26.81 [24.91, 28.75] | 10.25 [9.51, 11.08] | 55.05 [53.10, 57.15] | +0.44 [+0.30, +0.58] | +0.83 [-0.12, +1.87] |

#### `dim_nir_48` (blind gallery stats: `est_h=48`, `luma=0.095`, `noise=0.021`)
| Arm | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] | Delta mAP vs A3 | Delta Hit@10 vs A3 |
| --- | --- | --- | --- | --- | --- |
| `B0` | 3.83 [2.86, 4.85] | 1.54 [1.26, 1.88] | 15.17 [13.25, 17.08] | -1.66 [-1.93, -1.42] | -12.38 [-14.56, -10.40] |
| `A1` | 5.73 [4.70, 6.80] | 2.28 [1.97, 2.67] | 22.24 [20.22, 24.36] | -0.92 [-1.15, -0.69] | -5.31 [-7.30, -3.43] |
| `A2` | 8.28 [7.10, 9.51] | 2.84 [2.52, 3.23] | 26.19 [24.18, 28.16] | -0.36 [-0.48, -0.24] | -1.37 [-2.51, -0.21] |
| `A3` | 9.09 [7.89, 10.34] | 3.20 [2.85, 3.62] | 27.55 [25.58, 29.53] | 0.00 | 0.00 |
| `A3_hist` | 9.47 [8.23, 10.73] | 3.23 [2.88, 3.65] | 27.73 [25.82, 29.74] | +0.03 | +0.18 |
| `A4_rank_k` | 10.69 [9.45, 11.96] | 3.75 [3.35, 4.22] | 31.38 [29.34, 33.32] | +0.55 [+0.46, +0.65] | +3.83 [+2.86, +4.76] |
| `A4_full` | 10.93 [9.64, 12.26] | 3.74 [3.35, 4.22] | 31.26 [29.18, 33.26] | +0.55 [+0.46, +0.63] | +3.71 [+2.82, +4.64] |
| `A5` | 9.62 [8.41, 10.87] | 3.20 [2.85, 3.60] | 26.81 [24.86, 28.75] | +0.00 [-0.10, +0.11] | -0.74 [-1.89, +0.41] |

#### `dim_nir_64` (blind gallery stats: `est_h=64`, `luma=0.096`, `noise=0.021`)
| Arm | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] | Delta mAP vs A3 | Delta Hit@10 vs A3 |
| --- | --- | --- | --- | --- | --- |
| `B0` | 7.78 [6.47, 9.20] | 3.03 [2.61, 3.53] | 24.23 [21.88, 26.59] | -3.66 [-4.14, -3.22] | -19.74 [-22.11, -17.45] |
| `A1` | 13.60 [11.97, 15.25] | 4.88 [4.37, 5.47] | 35.48 [33.05, 37.87] | -1.81 [-2.18, -1.46] | -8.49 [-10.66, -6.30] |
| `A2` | 16.45 [14.93, 18.06] | 6.18 [5.67, 6.81] | 42.67 [40.63, 44.99] | -0.51 [-0.68, -0.35] | -1.31 [-2.45, -0.15] |
| `A3` | 17.22 [15.68, 18.91] | 6.69 [6.12, 7.36] | 43.97 [41.79, 46.27] | 0.00 | 0.00 |
| `A3_hist` | 17.22 [15.66, 18.92] | 6.70 [6.13, 7.38] | 43.79 [41.68, 46.10] | +0.01 | -0.18 |
| `A4_rank_k` | 19.51 [17.90, 21.28] | 7.52 [6.89, 8.26] | 46.62 [44.43, 49.02] | +0.83 [+0.71, +0.97] | +2.64 [+1.71, +3.58] |
| `A4_full` | 19.48 [17.81, 21.23] | 7.50 [6.88, 8.25] | 46.64 [44.37, 49.00] | +0.82 [+0.71, +0.94] | +2.67 [+1.79, +3.56] |
| `A5` | 18.38 [16.79, 20.11] | 6.94 [6.36, 7.59] | 45.13 [43.01, 47.38] | +0.25 [+0.11, +0.40] | +1.16 [+0.15, +2.17] |

## 5. Secondary Checks

### 5.1 Independent Garment-Brightness Stress Cell (`nir_garment_48`)

Gallery crops receive per-identity HSV hue-sector reflectance multipliers in `[0.45, 1.70]` modulated by saturation, followed by `dim` optics/noise at 48 px (completely independent of `renderer.py`). This cell was secondary and did not govern the primary gate.

| Arm | Rank-1 (%) [95% CI] | mAP (%) [95% CI] | Hit@10 (%) [95% CI] | Delta mAP vs A3 | Delta Hit@10 vs A3 |
| --- | --- | --- | --- | --- | --- |
| `B0` | 3.00 [2.18, 3.92] | 1.43 [1.19, 1.75] | 13.84 [11.99, 15.73] | -1.42 [-1.66, -1.20] | -11.55 [-13.59, -9.46] |
| `A1` | 5.52 [4.52, 6.60] | 2.12 [1.81, 2.51] | 19.71 [17.69, 21.80] | -0.73 [-0.96, -0.50] | -5.67 [-7.52, -3.84] |
| `A2` | 7.13 [6.01, 8.31] | 2.54 [2.23, 2.91] | 24.14 [22.23, 26.21] | -0.31 [-0.44, -0.20] | -1.25 [-2.54, +0.03] |
| `A3` | 7.48 [6.47, 8.62] | 2.85 [2.53, 3.25] | 25.39 [23.37, 27.43] | 0.00 | 0.00 |
| `A3_hist` | 7.57 [6.53, 8.70] | 2.87 [2.54, 3.26] | 25.33 [23.41, 27.27] | +0.02 | -0.06 |
| `A4_rank_k` | 8.97 [7.78, 10.23] | 3.35 [2.98, 3.81] | 28.18 [26.15, 30.25] | +0.50 [+0.40, +0.61] | +2.79 [+1.77, +3.83] |
| `A4_full` | 8.70 [7.54, 9.97] | 3.35 [2.98, 3.79] | 28.24 [26.22, 30.24] | +0.49 [+0.41, +0.59] | +2.85 [+1.90, +3.79] |
| `A5` | 7.42 [6.32, 8.57] | 2.74 [2.42, 3.13] | 23.66 [21.85, 25.52] | -0.11 [-0.21, -0.02] | -1.72 [-2.83, -0.63] |

Even under unknown per-garment brightness shifts, query-specific `A5` lost -0.11 mAP and -1.72 pp Hit@10 against `A3`, while shared `A4` gained +0.50 mAP and +2.79 pp Hit@10.

### 5.2 Daytime Safety Check (`clean_128`)

Blind gallery statistics correctly identified `clean_128` as color (`est_chroma = 0.066`, `is_monochrome = False`), so regime-gated daytime mode kept `clean_128` at exact `B0` performance (rank-1 75.33, mAP 50.28, Hit@10 91.30; drift = 0.00).

Forced stress test (applying `dim_gray_64` weighting matrices onto clean daytime embeddings without gating):
- `forced_A4_rank_k`: rank-1 76.16, mAP 50.58 (`+0.30` mAP [+0.11, +0.47]), Hit@10 91.51.
- `forced_A4_full`: rank-1 75.95, mAP 50.42 (`+0.13` mAP [-0.04, +0.31]), Hit@10 91.66.
- `forced_A5`: rank-1 75.12, mAP 49.87 (`-0.41` mAP [-0.59, -0.23]), Hit@10 90.59.

### 5.3 Disjoint Calibration Sanity Check (`train_cal`, 200 Reserved IDs)

Using 118 calibration IDs (one query per ID) to set a 90% split-conformal cutoff (`alpha = 0.10`) and evaluating on 307 queries from the remaining 80 disjoint IDs (gallery size 1,776; zero identity overlap with `train_fit`, `val_eval`, or test):

| Cell | Arm | Threshold | Eval Coverage | Mean List Size (of 1,776) | Reduction vs B0 |
| --- | --- | ---: | ---: | ---: | ---: |
| `dim_gray_48` | `B0` | 0.771 | 0.915 | 755.5 | 1.0x |
| `dim_gray_48` | `A3` | 0.331 | 0.899 | 155.1 | 4.9x |
| `dim_gray_48` | `A4_full` | 0.273 | 0.876 | 111.3 | 6.8x |
| `dim_nir_48` | `B0` | 0.770 | 0.893 | 699.1 | 1.0x |
| `dim_nir_48` | `A3` | 0.303 | 0.847 | 186.6 | 3.7x |
| `dim_nir_48` | `A4_full` | 0.206 | 0.873 | 188.0 | 3.7x |

Keeping calibration strictly disjoint from `train_fit` avoided the 0.728 coverage collapse seen in earlier in-sample probes, and `A3` cut review list sizes by 3.7x to 4.9x.

### 5.4 LLVIP Cross-Modal Stability Check (Thermal LWIR, Not 850 nm NIR)

Evaluated on 559 aligned visible-to-thermal pedestrian boxes (height >= 80 px, every 15th frame) across the 7 sealed LLVIP test sequences (19 to 24, 26), bootstrapped by the 7 sequence clusters (2,000 draws, seed 413). LLVIP infrared is 8 to 14 um thermal emission, not 850 nm active NIR.

| Height | Arm | Mean Same-Box Cos | Mean Unrelated Cos | Same - Unrelated Gap [7-seq 95% CI] |
| --- | --- | ---: | ---: | --- |
| 48 px | `B0` | 0.7729 | 0.7610 | 0.0119 [0.0095, 0.0140] |
| 48 px | `A1` | 0.8177 | 0.8011 | 0.0166 [0.0117, 0.0220] |
| 48 px | `A2` | 0.8254 | 0.8183 | 0.0071 [0.0030, 0.0121] |
| 48 px | `A3` | 0.0487 | 0.0051 | 0.0436 [0.0182, 0.0742] |
| 48 px | `A4_full` | 0.0447 | 0.0019 | 0.0429 [0.0193, 0.0720] |
| 48 px | `A5` | 0.0588 | 0.0078 | 0.0510 [0.0276, 0.0793] |
| 64 px | `B0` | 0.7744 | 0.7609 | 0.0135 [0.0110, 0.0158] |
| 64 px | `A1` | 0.8109 | 0.7926 | 0.0183 [0.0130, 0.0236] |
| 64 px | `A2` | 0.8236 | 0.8138 | 0.0098 [0.0051, 0.0154] |
| 64 px | `A3` | 0.0622 | 0.0067 | 0.0555 [0.0298, 0.0856] |
| 64 px | `A4_full` | 0.0589 | 0.0033 | 0.0556 [0.0312, 0.0851] |
| 64 px | `A5` | 0.0662 | 0.0079 | 0.0583 [0.0352, 0.0866] |

Unlabeled centering (`A3`) expanded the same-vs-unrelated cosine gap by 3.7x at 48 px and 4.1x at 64 px over `B0`, breaking the collapsed cosine cone (`~0.76 to 0.82`). Weighting (`A4_full`, `A5`) had overlapping 7-sequence CIs with `A3`.

## 6. Interpretation

1. **First-moment matching plus centering (`A1 -> A2 -> A3`) delivers the bulk of the training-free gain.** On frozen CLIP-ReID, removing resolution/color mismatch (`A1`, +1.81 mAP, +11.13 pp Hit@10), averaging over 32 blind night/NIR counterfactual views (`A2`, +0.94 mAP, +4.59 pp Hit@10), and subtracting the unlabeled domain means (`A3`, +0.53 mAP, +1.43 pp Hit@10) combined for +3.28 mAP and +17.15 pp Hit@10 over `B0` without retraining or using any test labels. Unlabeled current-gallery centering (`A3`, 6.23 mAP) and historical `train_fit` gallery centering (`A3_hist`, 6.26 mAP) behaved identically.
2. **Why shared weighting (`A4`) helped slightly (+0.83 mAP) while query-specific weighting (`A5`) did not (+0.14 mAP):** Estimating a 1,280-dimensional covariance from just `M = 32` noisy views of one query image has high sampling variance; even with ridge shrinkage, per-query singular vectors capture view-noise directions rather than stable nuisance axes. Averaging those exact same 32-view deviations across 1,794 `train_fit` crops (`A4`) stabilized the nuisance subspace and produced a real, statistically significant +0.83 mAP / +2.79 pp Hit@10 lift over `A3` across all five test cells, with `A4_rank_k` (`k=16`) matching `A4_full`. However, on frozen CLIP-ReID where absolute dark-48px mAP is low (3 to 11%), that +0.83 mAP lift remained below our pre-committed +1.50 mAP adoption threshold.
3. **Honest report sentence (pre-committed):** We tested query-specific and shared counterfactual covariance weighting against height-matched grayscale matching and centered 32-view query averaging on unseen Market-1501 identities at 48 and 64 px under frozen MSMT17 CLIP-ReID. Centered 32-view averaging (`A3`) raised 4-cell mAP from 2.95 to 6.23 (+3.28, 95% CI [+2.93, +3.67]) and Hit@10 from 23.97% to 41.11% (+17.15 pp, [+15.45, +18.88]) with zero daytime loss. Shared covariance weighting (`A4_rank_k`) added +0.83 mAP [+0.73, +0.93] and +2.79 pp Hit@10 [+2.30, +3.33] over `A3`, while query-specific covariance (`A5`) added +0.14 mAP [+0.05, +0.24] and +0.05 pp Hit@10 [-0.51, +0.64]. Because neither cleared our locked +1.50 mAP survival bar, we killed covariance weighting, kept `A3`, and kept the second-backbone gate closed.

## 7. Leak Checks and Compute Audit

| Check | Result | Evidence |
| --- | --- | --- |
| Identity disjointness | PASS | `train_ids & test_ids = 0`; `train_fit` (451), `train_cal` (200), `val_eval` (100) pairwise disjoint; `val_ids` matches `validation_ids.json` identically |
| Image byte overlap | PASS | `md5_train_intersect_test = 0`, `md5_query_intersect_gallery = 0` (`data_report.json`) |
| Checkpoint provenance | PASS | `MSMT17_clipreid_ViT-B-16_60.pth` sha256 `9974ef57...`, `ViT-B-16.pt` sha256 `5806e77c...`, 162/162 keys matched, 0 missing |
| Renderer inverse-crime isolation | PASS | AST audit of `renderer.py` confirmed 0 imports of `common`/`gallery_transforms` and 0 references to `DIM`/`DIM_STRONG`/noise constants |
| Closed-form `A5` algebra check | PASS | Max abs error vs explicit dense `P_q`: `4.82e-07` (`< 1e-5`); `lam=0` error: `0.0` |
| Validation shuffle null check | PASS | Shuffled `val_eval` `dim_gray_48` mAP = 2.27% (`< 3.0%`) |
| Sanity alarms | PASS | Zero alarms triggered (`dim_nir_48` gain < 25, weighting gain < 10, `clean_128` gated drift = 0.00, all scores finite with healthy variance) |
| GPU memory and wall time | PASS | GCP A100 shared with 4 detection jobs; cap 12.0 GB (`12/40`); peak allocated 2.93 GB; total runtime 34.2 min (preflight 0.5m, val 9.9m, test 21.2m, LLVIP 2.6m), well under 90 min cap |

## 8. Saved Outputs

All artifacts were pulled back to `/Volumes/Tashon/robotics/last-seen/results/query_exp/`:
- Locked plan and hash: `PLAN.md`, `PLAN.lock`
- Summaries: `preflight_and_baseline.json`, `val_selection.json`, `test_results.json`, `llvip_stability.json`, `data_report.json`, `train_val_split.json`
- Per-query arrays (44 `.npz` files covering every arm and cell with `q_index`, `q_pid`, `q_cam`, `AP`, `rank1`, `hit10`): `perquery/*.npz`
- Experiment code and logs: `code/{renderer.py,scoring.py,gallery_transforms.py,run_exp.py}`, `logs/{val.log,test.log,llvip.log}`
