# Detection Experiment Plan (Last Seen — P2 & P1 Light Regime)

**Created (UTC):** 2026-12-12T21:20:00Z (2026-12-13 02:50 IST)
**Owner:** Detection sub-agent (Perception lane — P2 LLVIP detection + P1 light-regime classifier)
**Code Freeze:** 09:00 IST | **Target measured numbers:** <= 06:30 IST

---

## 1. Detector & Weights Provenance

- **Single detector across all arms:** **RF-DETR Large** (`RFDETRLarge`, `rfdetr==1.13.2`, Apache 2.0)
  - Input resolution: **704×704** (never reduced below 704 unless OOM at batch 1 with gradient checkpointing, in which case fallback is RF-DETR Medium 576×576 and logged in a Revision).
  - Parameters: **33.93M** (`encoder='dinov2_windowed_small'`, 4 decoder layers, 300 queries, 90 COCO classes; `person` = class ID `1`).
- **Official COCO-pretrained starting weights (no thermal/LLVIP pretrained checkpoints):**
  - File: `/dev/shm/last-seen-hack/detect/weights/rf-detr-large-2026.pth`
  - Size: `135,954,129` bytes (MD5 validated by `rfdetr`)
  - SHA-256: `0f4e20e19a99c0f8a62b5685f57f6c8b5c371c59081feda6752a0561a79ccf38`
  - Key check: `loaded=509`, `missing=1` (`_kp_active_mask`, unused keypoint buffer), `unexpected=0`.
- **GPU memory cap:** `torch.cuda.set_per_process_memory_fraction(7.5 / 46.0)` enforced at start of every GPU script. Peak VRAM logged in every result JSON.

---

## 2. Dataset, Splits & Leakage Audit (Already Completed)

- **Dataset:** LLVIP (`LLVIP.zip` exact size `4,003,858,172` bytes; non-commercial academic license, attribution required). Extracted to `/dev/shm/last-seen-hack/detect/data/LLVIP` (`LLVIP.DONE` written; images read-only thereafter).
- **Annotations:** Pascal VOC XML (`LLVIP/Annotations/*.xml`), 100% `person` class, shared identically across paired visible and infrared images (`1280×1024`). Visually verified via paired box overlays (`gt_overlay_190029_{visible,infrared}.png`, `gt_overlay_210218_{visible,infrared}.png`).
- **Official split counts:**
  - `train`: 12,025 paired images (19 scenes: `01..18, 25`), 34,135 person boxes (2 empty images).
  - `test`: 3,463 paired images (7 scenes: `19..24, 26`), 8,302 person boxes (0 empty images).
    - Test GT height bins: `<32 px`: `n=3` (tiny-n flagged), `32-48`: `n=56`, `48-64`: `n=64`, `64-96`: `n=222`, `96-128`: `n=302`, `>128`: `n=7,655` (median `247 px`).
- **Leakage check results (`llvip_audit.json`):**
  - Filename overlap train vs test: **0**.
  - Shared scene prefixes (first 2 digits): **0** (`[]`).
  - 64-bit DCT perceptual hash NN distance (test → train):
    - Infrared: `min_hamming = 10`, `0` frames `<= 6`, `0` frames `<= 8`, `median = 18.0`, `0` pairs with tiny16 pixel L1 `< 10`.
    - Visible: `min_hamming = 4`, `1` frame `<= 6` (dark scene from different camera, L1 = `9.24`), `10` frames `<= 8`, `median = 18.0`.
  - Every test evaluation reports both `metrics_all` and `metrics_unseen_phash_gt6`.
- **Contiguous scene-based validation split carved from TRAIN (zero test peeking):**
  - `train_fit`: **10,117 images** (15 scenes: `01..15`).
  - `train_val`: **1,908 images** (4 whole scenes: `16, 17, 18, 25`; zero scene or frame overlap with `train_fit`).
  - Training scripts **never** read `LLVIP/*/test` images or test labels.

---

## 3. Frozen Evaluator & Confidence Threshold Rule

- **Frozen evaluator:** `eval_detect.py` (`chmod a-w`, SHA-256 recorded in `PLAN.lock` and printed in every result JSON).
  - Greedy 1-to-1 matching at IoU `0.5`, person class (`class_id == 1`) only.
  - Reports recall per GT height bin (`<32`, `32-48`, `48-64`, `64-96`, `96-128`, `>128`, plus `small_<64`, `mid_64_128`, `overall`) with 2,000-sample image-level bootstrap 95% CIs (seed 42), `tiny_n_flag` for `n < 20`, and `FP/image` with 95% CI.
  - Saves per-GT-box (`_per_box.csv`) and per-image (`_per_image.csv`) records for every arm/condition to enable exact paired bootstrap differences and independent verification.
- **Frozen confidence threshold selection rule (picked ONCE on `train_val`, never on test):**
  - Run zero-shot `RFDETRLarge` on `train_val` visible (`whole`, `brightening=none`), sweeping `{0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60}`.
  - Select the threshold that maximizes overall recall subject to `FP/image <= 0.15` (if none satisfies `<= 0.15`, select the threshold with minimum `FP/image`).
  - Freeze that single threshold across **all** test evaluations (zero-shot visible, zero-shot infrared, brightening conditions, 2×2 tiling, and fine-tuned checkpoints).

---

## 4. Run Matrix

| Arm | Model & Weights | Modality | Condition / Mode | Input Res | Purpose |
|---|---|---|---|---|---|
| Cal-0 | RF-DETR Large (COCO) | visible (`train_val`) | whole, none, sweep | 704×704 | Pick frozen confidence threshold once |
| ZS-Vis | RF-DETR Large (COCO) | visible (`test`) | whole, none | 704×704 | Night colour baseline |
| ZS-IR | RF-DETR Large (COCO) | infrared (`test`) | whole, none | 704×704 | Zero-shot infrared baseline |
| Bright-G05 | RF-DETR Large (COCO) | visible (`test`) | whole, gamma=0.5 | 704×704 | Brightening ablation (gamma 0.5) |
| Bright-CLAHE | RF-DETR Large (COCO) | visible (`test`) | whole, CLAHE-L | 704×704 | Brightening ablation (CLAHE on luminance) |
| Tile-ZS-Vis | RF-DETR Large (COCO) | visible (`test`) | tiled 2×2 (~20% ovlp, NMS 0.5) | 704×704/tile | Small-box tiling test (zero-shot visible) |
| Tile-ZS-IR | RF-DETR Large (COCO) | infrared (`test`) | tiled 2×2 (~20% ovlp, NMS 0.5) | 704×704/tile | Small-box tiling test (zero-shot IR) |
| FT-IR | RF-DETR Large (fine-tuned IR) | infrared (`test`) | whole, none | 704×704 | Fine-tuned IR main result |
| Tile-FT-IR | RF-DETR Large (fine-tuned IR) | infrared (`test`) | tiled 2×2 (~20% ovlp, NMS 0.5) | 704×704/tile | Small-box tiling test (fine-tuned IR) |
| FT-Vis (opt) | RF-DETR Large (fine-tuned Vis) | visible (`test`) | whole, none | 704×704 | Optional visible fine-tune if time allows |

---

## 5. Fine-Tuning Hyperparameters & Checkpoint Selection

- **Architecture & head:** RF-DETR Large (`704×704`), keeping the 90-class COCO classification head and supervising `person = class_id 1` (zero re-initialization; preserves pretrained COCO person representations and exact evaluator compatibility).
- **Precision & memory:** PyTorch AMP (`bfloat16` on L40S; fallback `float16`+GradScaler if needed), `gradient_checkpointing=True` if needed to stay well inside 7.5 GB VRAM cap.
- **Batching:** Micro-batch size `2` (or `4` if peak VRAM < 6.5 GB) × gradient accumulation to effective batch size **16**.
- **Optimizer & schedule:** AdamW (`weight_decay = 1e-4`), differential LR (`lr_decoder_head = 1e-4`, `lr_encoder = 2e-5`), linear warmup over 10% of total steps, cosine decay to `1e-6`, gradient norm clipping `0.1`.
- **Augmentations:** Random horizontal flip (`p=0.5`), mild random brightness/contrast jitter (`±15%`).
- **Epochs:** Time 1 epoch on `train_fit` first; target **5 epochs** (fitting cleanly before 06:30 IST). Save weights-only (`state_dict`) checkpoint at end of each epoch to `/dev/shm/last-seen-hack/detect/checkpoints/` (~135 MB each; keep only best + latest or overwrite single `best.pth` only if disk allows — respecting no-deletion rule, save only when `val_f1` improves or save `best_ir.pth` at final selection? Better: evaluate in-memory at the end of each epoch on `train_val`, keep best `state_dict` in CPU RAM, and write ONLY the single best checkpoint `rfdetr_large_ft_ir_best.pth` (~135 MB) once at the end of training! Zero wasted `/dev/shm` space and zero deletions!).
- **Checkpoint selection rule:** Score every epoch in-memory on `train_val` infrared at the frozen threshold; select the epoch maximizing `train_val` F1 (if tied, higher recall). Evaluate ONLY that single selected checkpoint on LLVIP test via the frozen `eval_detect.py`.

---

## 6. Preflight Checks (Mandatory Before Full Fine-Tuning)

1. Finite loss at step 0 on `train_fit` infrared micro-batch.
2. Parameters measurably change after 1 optimizer step (`L2 norm diff > 0`).
3. One-batch overfit: loss drops substantially over 30 steps on a single 4-image `train_fit` batch.
4. Save-reload-eval round trip: save a temporary preflight checkpoint (`preflight_roundtrip.pth`), run frozen `eval_detect.py` twice on 32 `train_val` images (before/after reload), confirm bitwise-identical recall and FP/image.

---

## 7. Expected Results (Written Before Running Any Test Eval)

- **Zero-shot visible vs infrared:** High recall (`~0.80–0.90`) in `>128 px` visible, markedly lower on infrared (`~0.50–0.75`) due to COCO-to-thermal domain shift, and steep drop below `64 px`. Note `<32 px` has only `n=3` GT boxes in test (flagged as tiny-n, not a reliable rate).
- **Brightening test (visible):** Gamma 0.5 and CLAHE on luminance will change recall by **under 3 percentage points** (likely neutral or slightly negative due to amplified night noise / shifted distribution). Adopt brightening **only** if it adds **>= 3.0 points** with 95% CI above 0.
- **Tiled 2×2 inference:** Raises recall in `<32` (tiny n) and `32-48` / `48-64` bins by several points (~+3 to +15 pts), matters little above `64 px` (<2 pts), and costs ~4× inference time per image (with potentially higher FP/image from duplicate edge detections).
- **Fine-tuned RF-DETR Large (infrared):** Substantial recall gain on infrared (+15 to +40 points overall, reaching `~0.85–0.96` in `>128 px`, consistent with LLVIP YOLOv5 IR AP50 0.965). Any gain >30 pts will be verified against the near-duplicate audit (`0` IR test frames with phash Hamming <= 6).
- **P1 light-regime classifier:** Logistic regression on 5 image features (mean luminance, mean saturation, channel agreement R≈G≈B, dark-pixel share, bright point-light blob count/area) trained on Market-1501 (day, read-only), LLVIP visible (`night_colour`), LLVIP infrared (`infrared`) achieves >95% held-out accuracy across the 3 classes; note explicitly that grayscale alone is weak evidence of infrared.

---

## 8. Alarms That Trigger Immediate Investigation

- Recall `> 0.99` in small height bins (`<64 px`).
- Identical numbers across different conditions or arms.
- Brightening conditions not shifting mean pixel intensity (`|after - before| <= 1.0`).
- GT box counts differing between visible and infrared on paired test images.
- Any unexpected loss spike / NaN during training.

---

## Revisions
- **2026-12-12T21:23:00Z (Cal-0 threshold lock):** Ran frozen `eval_detect.py` (`sha256=a1686603...`) on `train_val` visible (1,908 images, scenes `16, 17, 18, 25`). Per the pre-registered Section 3 rule (highest recall with `FP/image <= 0.15`), selected and froze **`threshold = 0.55`** (`recall = 0.4977`, `precision = 0.8886`, `F1 = 0.6381`, `FP/image = 0.1305`). Original pre-run lock hash in `PLAN.lock` preserved unchanged.
- **2026-12-12T21:25:30Z (Storage note):** `/workspace` network volume remained at 0 bytes free quota (rejecting even 5–10 KB writes with `Disk quota exceeded`). All authoritative scripts, `PLAN.md`, `PLAN.lock`, logs, results, and per-box CSVs are stored under `/dev/shm/last-seen-hack/detect/work/` (within the 15 GB `/dev/shm` budget) and mirrored to `/Volumes/Tashon/robotics/last-seen/` on the Mac.
- **2026-12-12T21:30:00Z (Orchestrator LLVIP split & GPU cap update, before fine-tuning):**
  - GPU memory cap tightened from `7.5 GB` to **`6.5 GB`** (`torch.cuda.set_per_process_memory_fraction(6.5 / 46.0)`) in `train_rfdetr_large_v2.py` to accommodate a third agent.
  - Because train-train sequences `{05, 06, 08, 09, 16}` are visually related, updated the training validation split (`llvip_splits_v2.json`) BEFORE fine-tuning so `{05, 06, 08, 09, 16}` stay together in `train_fit` (10,081 images, 15 sequences) and `train_val` holds out whole sequences `['15', '17', '18', '25']` (1,944 images).
  - Primary uncertainty intervals switched to **sequence-level cluster bootstrap** (resampling the 7 test sequences `19..24, 26`) plus per-sequence recall tables in `analyze_and_export_v2.py`; image-level bootstrap CIs are kept alongside and labelled as image-level. Frozen `eval_detect.py` (`chmod a-w`) remains untouched.
  - Added same-camera **Sequence 26 Day (`lum >= 90`, n=215) vs Mid (`45..90`, n=105) vs Night (`lum < 45`, n=213)** analysis (bimodal gap with 0 frames in `80 <= lum < 100`).
- **2026-12-12T22:10:00Z / 2026-12-13 03:40 IST (Lead agent threshold-free integrity check):**
  - Without modifying frozen `eval_detect.py` (`chmod a-w`) or changing the pre-registered primary frozen-threshold (`0.55`) protocol, added companion script `eval_threshold_free.py` to report two threshold-free / FA-matched metrics alongside every visible and infrared arm (zero-shot and fine-tuned, `train_val` and `test`):
    1. **AP50** (person, IoU 0.5, all-point PR AUC down to score `0.01`) overall and per sequence.
    2. **Recall at matched false-alarm rate (`0.05 FP/image`)**, selecting the exact threshold `<= 0.05 FP/image` separately per checkpoint on `train_val` (zero test peeking) and evaluating on `test` with sequence-cluster and image-level 95% CIs.
  - All extra metrics are explicitly labelled as added at 03:40 IST after seeing the epoch-0 infrared `train_val` result.
