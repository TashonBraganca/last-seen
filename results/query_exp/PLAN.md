# Query-Side Night and Infrared Matching Plan (query_exp)

Locked before opening any Market-1501 test result beyond the published frozen baseline (`clean_128`: rank-1 75.33, mAP 50.28).

## 1. Goal and Governance
This experiment executes the six-arm comparison agreed in `/Volumes/Tashon/robotics/docs/last-seen/research/debate.md` between Gemini Neon and GPT-6.2 Sol for Last Seen. We test whether query-side simulated night/near-infrared view averaging, unlabeled gallery centering, shared nuisance covariance weighting, and query-specific covariance weighting improve cross-camera retrieval on a frozen Re-ID backbone.

Hard rules:
- One change per arm on identical cached gallery embeddings per cell.
- Market-1501 test (3,368 queries, 15,913 gallery crops after junk removal) and LLVIP test sequences (19 to 24, 26) stay sealed until this plan is locked, the baseline gate passes, and all hyperparameters are frozen on validation.
- No test-transform constants (`DIM`, `DIM_STRONG`, `blur_sigma`, `gamma`, `gain`, `read_noise`, `shot_noise`) may be imported by the query counterfactual renderer. All query rendering uses only unlabeled gallery summary statistics `(est_h, est_luma_mean, est_luma_std, est_noise_ratio)` and physics-inspired spectral/albedo priors.
- GPU memory cap: 12 GB on the shared GCP A100 40 GB (`torch.cuda.set_per_process_memory_fraction(12/40)`). Work only under `/data/query_exp/` on the VM. Do not touch `/data/detect` or `/dev/shm` on the VM.

## 2. Backbones and Reproduction Gate
1. Primary backbone: Frozen `CLIP-ReID` ViT-B/16 trained on MSMT17 (`MSMT17_clipreid_ViT-B-16_60.pth`, expected sha256 `9974ef57c418e8c88e59581f66f3f53fbe02f879311f7438009f84fd150b1c63`; base `ViT-B-16.pt`, expected sha256 `5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f`). Feature recipe matches `/dev/shm/last-seen-hack/reid/README_FOR_OTHER_AGENTS.md`: `cat(CLS 768, proj CLS 512)` before BN, L2-normalized, bf16 autocast, 256x128 bilinear input, mean/std 0.5, fixed batch size 256 for gallery noise seeding.
2. Mandatory reproduction gate: Before running any experimental arm on test, reproduce `clean_128` on Market-1501 test against the reference frozen evaluator (`rank-1 = 75.33`, `mAP = 50.28`). Tolerance: within 0.50 points on both rank-1 and mAP. If reproduction fails, stop immediately and report.
3. Gated second backbone: Frozen `SOLIDER-S` trained on MSMT17 (`solider_small.pth`, expected sha256 `5d65814904b9c8110d7e199947f366306432f2a87845e561692dbde875fb3836`). Run SOLIDER-S ONLY if frozen CLIP-ReID clears the weighting survival bar (Section 7) and sufficient GPU time remains before the 90-minute cap and 06:30 IST deadline.

## 3. Data and Identity-Disjoint Splits
All splits are derived deterministically from `Market-1501-v15.09.15.zip` (train: 12,936 crops, 751 IDs; query: 3,368 crops, 750 IDs; gallery: 19,732 crops, 15,913 after dropping `pid == -1` junk and keeping `pid == 0` distractors).

Market `bounding_box_train` (751 IDs) is partitioned into three strictly identity-disjoint subsets:
- `val_eval` (100 IDs): The locked 100 `val_ids` from `train_val_split.json` (`RandomState(0)` over sorted train IDs). Structured into validation queries and validation gallery using the exact `market.py:split_validation()` rule (first crop per eligible ID+camera with at least 2 cameras and at least 2 crops in that camera becomes a query; remaining crops form the gallery; zero crop overlap). Used ONLY for hyperparameter selection (`lambda`, `k`, albedo scale) and pre-test validation diagnostics.
- `train_fit` (451 IDs): First 451 IDs of the remaining 651 `fit_ids` after shuffling with `np.random.default_rng(413)`. Used ONLY to fit:
  - Query-side reference mean `mu_ref_q` for A3 (mean of M=32 view means across `train_fit` crops).
  - Historical unlabeled gallery reference mean `mu_ref_g_hist` (used in the historical-centering sensitivity check).
  - Global nuisance covariance `Sigma_global` for A4 (averaged per-image 32-view centered covariance across `train_fit` crops).
- `train_cal` (200 IDs): Remaining 200 IDs of `fit_ids`, split 120 fit / 80 check by ID for any post-hoc threshold/conformal calibration check so calibration never shares identities with `train_fit`, `val_eval`, or test.

Sealed Market Test (750 query IDs): Standard Market-1501 protocol (drop `pid == -1` junk, keep `pid == 0` distractors, exclude same-ID same-camera gallery items per query).

Secondary LLVIP Stability Split: LLVIP test sequences 19 to 24 and 26 (7 held-out sequences, read-only from `/data/detect/data/LLVIP`). Used only as a descriptive visible-to-thermal stability diagnostic (bootstrapped across the 7 sequence clusters, never by frame), explicitly labeled thermal LWIR rather than 850 nm NIR.

## 4. Evaluation Cells
Primary decision cells (4 cells, averaged equally per query for decision gating):
- `dim_gray_48`, `dim_gray_64` (frozen `common.py` `dim_gray` at 48 and 64 px)
- `dim_nir_48`, `dim_nir_64` (frozen `common.py` `dim_nir` at 48 and 64 px)

Safety and secondary cells:
- `clean_128` (daytime safety check: regime-gated daytime mode must stay within 0.5 mAP of B0; also report a forced-night-transform stress check using the 64 px A4/A5 weights to measure daytime identity loss if mis-gated).
- `nir_garment_48` (secondary garment-brightness stress cell): Independent gallery transform NOT shared with the query renderer. Applies deterministic per-pixel HSV hue-bucketed brightness multipliers (6 hue sectors mapped to fixed pseudo-random reflectance factors in `[0.45, 1.70]` by crop-independent hash of `(pid, hue_sector)` so the same person's garments have consistent but unknown NIR reflectance across cameras, blended by saturation so neutral gray/skin stays stable), followed by `dim` optics/noise and area-downsampling to 48 px. Evaluated as a secondary check only; does not determine the primary gate.
- `llvip_test` (secondary cross-modal stability check): Same-box vs unrelated-box cosine discrepancy across the 7 LLVIP test sequences at 48 and 64 px.

## 5. Six-Arm Ablation Ladder (One Change Per Arm)
Every arm scores against the exact same frozen gallery features `G` extracted once per cell.

1. `B0` (Clean baseline): Clean 128 px query `f(q_clean)`, unit-normalized cosine vs `G`.
2. `A1` (Single height-matched grayscale query): Area-downsample `q` to target height `est_h` (estimated from unlabeled gallery crop height), convert to luma grayscale (3 channels), embed `f(T_gray(q))`, unit-normalized cosine vs `G`. (In `clean_128` daytime mode, `A1` equals `B0`.)
3. `A2` (Query mean over M=32 simulated night/NIR views): Render `M=32` target-regime views `{T_m(q)}_{m=1}^{32}` at height `est_h` using ONLY unlabeled gallery summary statistics `(est_h, est_luma_mean, est_luma_std, est_noise_ratio)` (blindly estimated from gallery pixels). Each view combines:
   - Random positive spectral channel mix `w ~ Dirichlet(1.2, 1.2, 1.2)`.
   - Unsupervised 4-cluster garment/body soft partition of `q` in `(R, G, B, 0.5*y)` with independent per-region log-uniform albedo scaling on chromatic regions (scale `s_albedo` chosen on `val_eval` from `{0.0, 0.35}` and held fixed for A2 through A5).
   - Blur jitter `sigma ~ Uniform(0.3, 1.1)`, blind gamma/gain tone matching to `(est_luma_mean, est_luma_std)` with +/-20% jitter, and Gaussian-shot noise matching `est_noise_ratio`, quantized to 8-bit.
   Embed all 32 views with the frozen backbone, unit-normalize each view `e_m`, and take `mu_q = normalize(mean_m(e_m))`. Score with `dot(mu_q, g)`.
4. `A3` (A2 + unlabeled gallery centering): Subtract the `train_fit` query-mean reference `mu_ref_q` from `mu_q` and subtract the unlabeled target gallery mean `mu_g = mean(G)` from every gallery vector `g`, then L2-normalize both: `q_c = normalize(mu_q - mu_ref_q)`, `g_c = normalize(g - mu_g)`. Score with `dot(q_c, g_c)`. Sensitivity check: also report `A3_hist` using historical unlabeled gallery mean `mu_ref_g_hist` computed from `train_fit` target-condition crops instead of current gallery `mean(G)`.
5. `A4` (A3 + global covariance weighting fit on `train_fit`): Compute `Sigma_global = (1 / (N_fit * M)) sum_{i in train_fit} C_i^T C_i` from the exact same M=32 centered view deviations `C_i = E_i - mean(E_i)` on `train_fit` (zero test-transform leakage). Apply ridge-whitening `P_global = (I + lambda_g * Sigma_global)^(-1/2)` to centered `q_c` and `g_c`, L2-normalize both, and compute cosine similarity. Report two variants:
   - `A4_rank_k`: truncated top-`k` eigenspace of `Sigma_global` (`k in {8, 16, 32}`, `lambda_g in {1, 3, 10, 30, 100, 300, 1000}` selected on `val_eval`).
   - `A4_full`: full-rank `Sigma_global` (`lambda_g in {1, 3, 10, 30, 100, 300, 1000}` selected on `val_eval`).
6. `A5` (A3 + query-specific covariance weighting from the 32 views): For each query `q`, compute `C_q = E_q - mean(E_q)` and `Sigma_q = (1/M) C_q^T C_q` via thin SVD of `C_q`. Keep top-`k` singular vectors (`k in {4, 8, 16, 31}` and `lambda_q in {1, 3, 10, 30, 100, 300, 1000}` selected on `val_eval`). Apply `P_q = (I + lambda_q * U_k diag(s_k^2 / M) U_k^T)^(-1/2)` in closed form to `q_c` and `g_c`, L2-normalize both, and compute cosine similarity.

All hyperparameters (`s_albedo`, `k_g`, `lambda_g_k`, `lambda_g_full`, `k_q`, `lambda_q`) are selected strictly on `val_eval` mean mAP across the 4 validation decision cells (`dim_gray_48`, `dim_gray_64`, `dim_nir_48`, `dim_nir_64`) and frozen before running on Market test.

## 6. Metrics and Statistical Inference
Per cell and per arm:
- `mAP` (percentage, standard Market-1501 protocol)
- `Rank-1` (percentage)
- `Hit@10` (percentage of queries with at least one valid positive gallery match in the top 10 ranked candidates; operational 10-review-slot metric)

Uncertainty:
- Paired 95% bootstrap confidence intervals over the 750 query identities (2,000 multinomial identity resamples, `seed=413`, matching `bakeoff/metrics.py`).
- For the 4-cell decision summary, average each query's AP, rank-1, and hit@10 across the 4 decision cells first so the same query identities stay paired across cells and arms.
- Save per-query `.npz` files (`q_index`, `q_pid`, `q_cam`, `AP`, `rank1`, `hit10`) for every arm and cell.

## 7. Pre-Committed Predictions, Success Threshold, and Kill Rule
Predictions before seeing any test result:
- `B0`: Very low on 48 and 64 px dim monochrome (expected single-digit mAP at 48 px, ~10 to 15 mAP at 64 px).
- `A1 vs B0`: Large gain (+4 to +10 mAP) from removing coarse resolution and color mismatch.
- `A2 vs A1`: Modest positive gain (+1 to +4 mAP) from averaging out single-view spectral/noise variance.
- `A3 vs A2`: Strong positive gain (+3 to +8 mAP and +4 to +10 pp Hit@10) from removing residual clean-to-dark domain mean shift.
- `A4 vs A3`: Uncertain (+0 to +2.5 mAP); full-rank likely beats low-rank `k`.
- `A5 vs A3`: Uncertain (-0.5 to +2.5 mAP) on `dim_gray`/`dim_nir`; higher upside on `nir_garment_48` where per-query garment albedo variance is largest.

Success threshold and kill rule (evaluated on the 4-cell decision average `dim_gray_48`, `dim_gray_64`, `dim_nir_48`, `dim_nir_64`):
1. **Weighting survival rule (A4 or A5 vs A3)**: Covariance weighting survives ONLY IF:
   - `Delta mAP (weighting - A3) >= +1.50` points, AND
   - Paired 95% bootstrap CI for `Delta mAP` lies strictly above `0`, AND
   - `Delta Hit@10 (weighting - A3) > 0` with paired 95% bootstrap CI above `0` (gains must hold at ten review slots), AND
   - Regime-gated `clean_128` stays within `0.50` mAP of `B0`.
   Otherwise, **kill covariance weighting**, keep `A3` (if `A3` beats `A2`, `A1`, and `B0` with 95% CI > 0), and report the honest null result for weighting.
2. **Query-specific locality claim (A5 vs A4)**: A claim that query-specific covariance beats shared covariance requires `A5` to pass the survival rule above AND beat the strongest `A4` arm (`Delta mAP (A5 - A4) > 0` with paired 95% CI > 0).
3. **Second backbone gate (SOLIDER-S)**: Run `SOLIDER-S` only if CLIP-ReID weighting passes Rule 1 and remaining wall-clock/GPU budget permits finishing before 06:30 IST.

## 8. Leak Checks and Sanity Alarms
All checks run automatically and are logged in `leak_checks.json` and `REPORT.md`:
1. **Identity disjointness**: Assert zero overlap among `train_fit` (451 IDs), `train_cal` (200 IDs), `val_eval` (100 IDs), and Market test query/gallery IDs (750 IDs).
2. **Image byte overlap**: Assert zero MD5 overlap between Market train and test crops, and zero crop overlap between validation query and validation gallery.
3. **Checkpoint provenance**: Verify SHA-256 of `MSMT17_clipreid_ViT-B-16_60.pth` (`9974ef57...`) and `ViT-B-16.pt` (`5806e77c...`); assert 0 missing backbone keys; reject any Market-trained checkpoint.
4. **Inverse-crime isolation check**: Assert via AST inspection that the counterfactual renderer module does not import `common.py` or reference `DIM`/`DIM_STRONG` constants; verify gallery stats are computed only from gallery images (never queries) and `mu_ref_q` is computed only from `train_fit` (never test queries).
5. **Closed-form algebra check**: Verify the `O(dk)` closed-form `A5` scorer matches explicit matrix multiplication `norm(P_q q_c) @ norm(P_q g_c).T` within `1e-5` max abs error, and `lambda = 0` matches `A3` identically (`< 1e-6`).
6. **Shuffle null check**: Shuffle query IDs on `val_eval` and verify mAP drops near chance (`< 3%`).
7. **Too-good-to-be-true alarm**: Halt and audit wiring/leakage if any arm gains more than +25 mAP over `B0` on `dim_nir_48`, if `A4/A5` gains more than +10 mAP over `A3`, if `clean_128` shifts by more than 0.5 mAP under daytime gating, or if any arm produces NaN/Inf or near-zero score variance.

## 9. Compute Budget
Target machine: GCP VM `lastseen-a100` (A100 40 GB shared with 4 detection fine-tunes using ~20 GB).
- Memory limit: `torch.cuda.set_per_process_memory_fraction(12/40)` (<= 12 GB; CLIP-ReID bf16 batch 256 expects ~1.5 to 2.5 GB peak).
- Estimated GPU time (CLIP-ReID):
  - Data prep & baseline gate (`clean_128`): ~1 min
  - `train_fit` M=32 view extraction (subset of 2,000 balanced crops across all 451 IDs, ~64,000 forwards per height x 2 heights = 128k forwards): ~2 min
  - `val_eval` extraction + grid search (4 cells x 357 queries x 32 views): ~2 min
  - Sealed Market test gallery extraction (6 cells x 15,913 crops): ~2 min
  - Sealed Market test query M=32 extraction (5 dark/NIR cells x 3,368 queries x 32 views = ~540k forwards at ~2,000 img/s): ~5 to 10 min
  - Closed-form scoring (B0..A5), bootstrap CIs, LLVIP stability check, and audits: ~5 min
  - Total CLIP-ReID estimate: ~17 to 25 minutes (well under the 90-minute cap).
- If SOLIDER-S gate passes: ~25 to 35 additional minutes, still under 60 minutes total.
