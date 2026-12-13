# A100 detection runs: plan and predictions (written 03:55 IST, 13 Dec, before any A100 result)

## What runs
Four RF-DETR Large fine-tunes on the GCP A100 (lastseen-a100), launched 22:20:39 UTC (03:50 IST).
Code, splits, weights and evaluator are byte-identical to the pod detection agent's locked protocol:
- train_rfdetr_large_v5.py sha256 dbd8975d... (same as pod)
- llvip_splits_v2.json sha256 d071fb5e... (train_fit 10,081 scenes 01..14 minus none plus 16 group; train_val 1,944 scenes 15,17,18,25; test never opened, asserted in code)
- rf-detr-large-2026.pth sha256 0f4e20e1... (official COCO weights, same as pod)
- eval_detect.py sha256 a1686603... (frozen evaluator, same as PLAN.lock)
- Hyperparameters: batch 4 x grad-accum 4, lr 1e-4, encoder lr 2e-5, weight decay 1e-4, frozen threshold 0.55, 5 epochs, no time budget.

| Run | Modality | Seed | Purpose |
|---|---|---|---|
| ft_vis_s42 | visible | 42 | night-colour fine-tune (the pod plan's optional FT-Vis arm) |
| ft_vis_s43 | visible | 43 | second seed for FT-Vis spread |
| ft_inf_s43 | infrared | 43 | seed replicate of the pod FT-IR run (seed 42) |
| ft_inf_s44 | infrared | 44 | seed replicate |

Known difference from the pod FT-IR run: the pod run has a 105-minute time budget and will likely stop after 4 of 5 epochs; the A100 runs complete all 5. The pod run is therefore not an exact replicate; seed spread is estimated from the two A100 infrared runs first.

## Predictions (before results)
- Visible fine-tune, train_val at threshold 0.55: recall rises over zero-shot visible by 5 to 15 points, false positives per image stay under 0.15.
- Infrared seed spread (s43 vs s44, best-epoch train_val recall at 0.55): under 2 points. Over 4 points means the fine-tune result is too noisy to report as a single number.
- Threshold-free check: infrared AP50 gain from fine-tuning is smaller than the frozen-threshold recall gain (0.152 to 0.766 after one epoch on the pod), because part of that jump is calibration.

## What would change the decision
- If visible fine-tuning lowers train_val recall or raises false positives above 0.15 per image, report the null and keep zero-shot for the night-colour row.
- If infrared seed spread exceeds 4 points, report the range, not one number.

## Evaluation
Test-set evaluation only after training ends, with the frozen eval_detect.py, by the lead agent, and bootstrap by test sequence (7 clusters). Every number labelled with its run and seed.
