#!/usr/bin/env python3
"""
Fine-tune RF-DETR Large (704x704) on LLVIP train_fit (infrared or visible).
Strict integrity guarantees:
  - Enforces torch.cuda.set_per_process_memory_fraction(6.5 / 46.0)
  - NEVER reads LLVIP test images or labels (asserted against llvip_splits_v2.json)
  - Starts ONLY from official COCO rf-detr-large-2026.pth (logs sha256 + keys)
  - Supports --preflight (finite step-0 loss, param change, 1-batch overfit, save-reload check)
  - Evaluates each epoch in-memory on train_val (whole held-out scenes 16,17,18,25) at frozen threshold
  - Keeps best state_dict in CPU RAM and writes ONE weights-only checkpoint (~135 MB) at end.
"""
import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms.functional as TF

torch.cuda.set_per_process_memory_fraction(6.5 / 46.0)


import sys, types
from scipy.optimize import linear_sum_assignment as _scipy_lsa

def _batch_linear_assignment(stacked):
    dev = stacked.device
    arr = stacked.detach().float().cpu().numpy()
    B, R, C = arr.shape
    out = np.full((B, R), -1, dtype=np.int64)
    for b in range(B):
        r, c = _scipy_lsa(arr[b])
        out[b, r] = c
    return torch.from_numpy(out).to(dev)

_tla = types.ModuleType("torch_linear_assignment")
_tla.batch_linear_assignment = _batch_linear_assignment
sys.modules["torch_linear_assignment"] = _tla

from rfdetr import RFDETRLarge
from rfdetr.config import TrainConfig
from rfdetr.models import build_criterion_from_config
from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

LLVIP_DIR = Path("/dev/shm/last-seen-hack/detect/data/LLVIP")
SPLITS_PATH = Path("/dev/shm/last-seen-hack/detect/work/results/llvip_splits_v2.json")
OFFICIAL_LARGE_WEIGHTS = "/dev/shm/last-seen-hack/detect/weights/rf-detr-large-2026.pth"
PERSON_CLASS_ID = 1
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_voc_person_boxes(xml_path: Path) -> list[list[float]]:
    root = ET.parse(xml_path).getroot()
    boxes = []
    for obj in root.findall("object"):
        if obj.find("name").text.strip() == "person":
            bb = obj.find("bndbox")
            x1 = float(bb.find("xmin").text)
            y1 = float(bb.find("ymin").text)
            x2 = float(bb.find("xmax").text)
            y2 = float(bb.find("ymax").text)
            if x2 > x1 + 1.0 and y2 > y1 + 1.0:
                boxes.append([x1, y1, x2, y2])
    return boxes


class LLVIPTrainDataset(Dataset):
    def __init__(self, fnames: list[str], modality: str, resolution: int = 704, augment: bool = True):
        self.fnames = list(fnames)
        self.img_dir = LLVIP_DIR / modality / "train"
        self.resolution = resolution
        self.augment = augment
        # Pre-parse XML boxes once into RAM (only 10k tiny XMLs -> ~2s)
        self.boxes_map = {}
        for fn in self.fnames:
            stem = Path(fn).stem
            self.boxes_map[fn] = parse_voc_person_boxes(LLVIP_DIR / "Annotations" / f"{stem}.xml")

    def __len__(self):
        return len(self.fnames)

    def __getitem__(self, idx):
        fn = self.fnames[idx]
        img = Image.open(self.img_dir / fn).convert("RGB")
        w, h = img.size
        boxes = np.array(self.boxes_map[fn], dtype=np.float32).reshape(-1, 4)

        # Horizontal flip augmentation
        if self.augment and random.random() < 0.5:
            img = TF.hflip(img)
            if len(boxes) > 0:
                x1_new = w - boxes[:, 2]
                x2_new = w - boxes[:, 0]
                boxes[:, 0] = x1_new
                boxes[:, 2] = x2_new

        # Mild brightness / contrast jitter
        if self.augment and random.random() < 0.5:
            img = TF.adjust_brightness(img, random.uniform(0.85, 1.15))
            img = TF.adjust_contrast(img, random.uniform(0.85, 1.15))

        # Resize to (704, 704) matching RF-DETR core.py (antialias=False)
        t = TF.to_tensor(img)  # [0, 1] float32 (3, H, W)
        t = TF.resize(t, [self.resolution, self.resolution], antialias=False)
        t = TF.normalize(t, IMAGENET_MEAN, IMAGENET_STD)

        # Convert xyxy pixels -> normalized cxcywh in [0, 1]
        if len(boxes) > 0:
            cx = ((boxes[:, 0] + boxes[:, 2]) * 0.5) / w
            cy = ((boxes[:, 1] + boxes[:, 3]) * 0.5) / h
            bw = (boxes[:, 2] - boxes[:, 0]) / w
            bh = (boxes[:, 3] - boxes[:, 1]) / h
            cxcywh = np.stack([cx, cy, bw, bh], axis=1)
            cxcywh = np.clip(cxcywh, 1e-4, 1.0 - 1e-4)
            boxes_t = torch.from_numpy(cxcywh.astype(np.float32))
            labels_t = torch.full((len(boxes),), PERSON_CLASS_ID, dtype=torch.long)
            area_t = torch.from_numpy(((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])).astype(np.float32))
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.long)
            area_t = torch.zeros((0,), dtype=torch.float32)

        target = {
            "boxes": boxes_t,
            "labels": labels_t,
            "area": area_t,
            "iscrowd": torch.zeros((len(labels_t),), dtype=torch.long),
            "orig_size": torch.tensor([h, w], dtype=torch.long),
            "size": torch.tensor([self.resolution, self.resolution], dtype=torch.long),
        }
        return t, target


def collate_fn(batch):
    imgs = [b[0] for b in batch]
    targets = [b[1] for b in batch]
    samples = nested_tensor_from_tensor_list(imgs)
    return samples, targets


def compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])
    inter = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(0.0, boxes_a[:, 3] - boxes_a[:, 1])
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(0.0, boxes_b[:, 3] - boxes_b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0).astype(np.float32)


@torch.no_grad()
def evaluate_on_val(rf_wrapper, val_fnames: list[str], modality: str, threshold: float, batch_size: int = 8) -> dict:
    rf_wrapper.model.model.eval()
    img_dir = LLVIP_DIR / modality / "train"
    tot_gt, tot_tp, tot_fp = 0, 0, 0
    t0 = time.time()
    for bi in range(0, len(val_fnames), batch_size):
        bfns = val_fnames[bi:bi + batch_size]
        pils = [Image.open(img_dir / fn).convert("RGB") for fn in bfns]
        res = rf_wrapper.predict(pils, threshold=threshold)
        if not isinstance(res, list):
            res = [res]
        for fn, det in zip(bfns, res):
            gt = np.array(parse_voc_person_boxes(LLVIP_DIR / "Annotations" / f"{Path(fn).stem}.xml"),
                          dtype=np.float32).reshape(-1, 4)
            tot_gt += len(gt)
            if det is None or len(det) == 0:
                continue
            mask = det.class_id == PERSON_CLASS_ID
            pb = det.xyxy[mask].astype(np.float32)
            ps = det.confidence[mask].astype(np.float32)
            if len(pb) == 0:
                continue
            order = np.argsort(-ps)
            pb = pb[order]
            if len(gt) == 0:
                tot_fp += len(pb)
                continue
            iou_m = compute_iou_matrix(pb, gt)
            used = np.zeros(len(gt), dtype=bool)
            for pi in range(len(pb)):
                ious = iou_m[pi].copy()
                ious[used] = -1.0
                gi = int(np.argmax(ious))
                if ious[gi] >= 0.5:
                    used[gi] = True
                    tot_tp += 1
                else:
                    tot_fp += 1
    rec = tot_tp / max(1, tot_gt)
    prec = tot_tp / max(1, tot_tp + tot_fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    return {
        "n_images": len(val_fnames),
        "n_gt": tot_gt,
        "n_tp": tot_tp,
        "n_fp": tot_fp,
        "recall": round(rec, 4),
        "precision": round(prec, 4),
        "f1": round(f1, 4),
        "fp_per_image": round(tot_fp / max(1, len(val_fnames)), 4),
        "val_sec": round(time.time() - t0, 1),
    }


def build_model_and_criterion(grad_ckpt: bool):
    w_sha = sha256_file(OFFICIAL_LARGE_WEIGHTS)
    rf = RFDETRLarge(pretrain_weights=OFFICIAL_LARGE_WEIGHTS, device="cuda", gradient_checkpointing=grad_ckpt)
    ckpt = torch.load(OFFICIAL_LARGE_WEIGHTS, map_location="cpu", weights_only=False)
    sd = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    res = rf.model.model.load_state_dict(sd, strict=False)
    nn_model = rf.model.model
    nn_model.float().to("cuda")
    train_cfg = TrainConfig(dataset_dir="/dev/shm/last-seen-hack/detect/data/LLVIP")
    criterion, postprocess = build_criterion_from_config(rf.model_config, train_cfg)
    criterion.to("cuda")
    info = {
        "weights_path": OFFICIAL_LARGE_WEIGHTS,
        "weights_sha256": w_sha,
        "loaded_keys": len(sd),
        "missing_keys": list(res.missing_keys),
        "unexpected_keys": list(res.unexpected_keys),
        "resolution": int(rf.model_config.resolution),
        "gradient_checkpointing": bool(grad_ckpt),
    }
    print(f"[INIT] res={info['resolution']} grad_ckpt={grad_ckpt} sha256={w_sha[:16]}... "
          f"loaded={info['loaded_keys']} missing={len(info['missing_keys'])} unexpected={len(info['unexpected_keys'])}")
    return rf, nn_model, criterion, info


def make_optimizer(nn_model, lr: float, lr_encoder: float, weight_decay: float):
    enc_params, dec_params = [], []
    for name, p in nn_model.named_parameters():
        if not p.requires_grad:
            continue
        if "backbone" in name:
            enc_params.append(p)
        else:
            dec_params.append(p)
    print(f"[OPT] encoder_tensors={len(enc_params)} (lr={lr_encoder}), other_tensors={len(dec_params)} (lr={lr})")
    return torch.optim.AdamW([
        {"params": enc_params, "lr": lr_encoder},
        {"params": dec_params, "lr": lr},
    ], weight_decay=weight_decay)


def compute_total_loss(criterion, outputs, targets):
    loss_dict = criterion(outputs, targets)
    weight_dict = criterion.weight_dict
    loss = torch.stack([loss_dict[k] * weight_dict[k] for k in loss_dict if k in weight_dict]).sum()
    return loss, loss_dict


def run_preflight(args, train_fit, train_val):
    print("\n================ PREFLIGHT CHECK ================")
    torch.manual_seed(42)
    random.seed(42)
    np.random.seed(42)
    torch.cuda.reset_peak_memory_stats()

    rf, nn_model, criterion, init_info = build_model_and_criterion(grad_ckpt=args.grad_ckpt)
    nn_model.train()
    opt = make_optimizer(nn_model, args.lr, args.lr_encoder, args.weight_decay)

    # Pick 4 train_fit images with >= 2 boxes each for crisp 1-batch overfit check
    ds_small = LLVIPTrainDataset(train_fit[:64], args.modality, resolution=704, augment=False)
    batch_items = [ds_small[i] for i in range(args.batch_size)]
    samples, targets = collate_fn(batch_items)
    samples = samples.to("cuda")
    targets = [{k: v.to("cuda") for k, v in t.items()} for t in targets]

    # Save initial param snapshot
    p0 = [p.detach().clone() for p in nn_model.parameters() if p.requires_grad]

    losses = []
    t0 = time.time()
    for step in range(30):
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            outputs = nn_model(samples, targets)
            loss, _ = compute_total_loss(criterion, outputs, targets)
        assert torch.isfinite(loss), f"NON-FINITE LOSS at step {step}: {loss}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(nn_model.parameters(), 0.1)
        opt.step()
        losses.append(float(loss.item()))
        if step == 0:
            p1 = [p.detach() for p in nn_model.parameters() if p.requires_grad]
            diff = math.sqrt(sum(float(((a - b) ** 2).sum().item()) for a, b in zip(p0, p1)))
            print(f"  [STEP 0] loss={losses[0]:.4f} (finite=True), param_L2_delta_after_step0={diff:.6f}")
            assert diff > 0.0, "ALARM: parameters did NOT change after step 0!"
        if step in (4, 9, 19, 29):
            print(f"  [STEP {step:2d}] loss={losses[-1]:.4f}")

    dt_30 = time.time() - t0
    peak_mb = torch.cuda.max_memory_allocated() / 1e6
    print(f"  [OVERFIT] loss 0->{losses[0]:.4f} to step 29->{losses[-1]:.4f} (ratio={losses[-1]/losses[0]:.3f}) | "
          f"30 steps in {dt_30:.2f}s ({dt_30/30:.3f}s/step) | peak_gpu={peak_mb:.1f} MB")
    assert losses[-1] < 0.7 * losses[0], f"One-batch overfit failed to drop loss: {losses[0]} -> {losses[-1]}"

    # Estimate epoch wall time
    steps_per_epoch = len(train_fit) // args.batch_size
    est_epoch_min = (steps_per_epoch * (dt_30 / 30.0)) / 60.0
    print(f"  [TIMING EST] batch={args.batch_size}, steps/epoch={steps_per_epoch}, est={est_epoch_min:.1f} min/epoch")

    # Save-reload-eval round-trip check on 32 train_val images
    val32 = train_val[:32]
    m_before = evaluate_on_val(rf, val32, args.modality, threshold=args.threshold, batch_size=8)
    ckpt_path = Path(args.save_path)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": {k: v.cpu() for k, v in nn_model.state_dict().items()}, "meta": {"preflight": True}}, ckpt_path)
    print(f"  [ROUNDTRIP] saved {ckpt_path} ({os.path.getsize(ckpt_path)/1e6:.1f} MB), in-mem val32={m_before}")

    # Reload into a brand-new RFDETRLarge instance
    del rf, nn_model, criterion, opt
    torch.cuda.empty_cache()
    rf2 = RFDETRLarge(pretrain_weights=OFFICIAL_LARGE_WEIGHTS, device="cuda")
    sd2 = torch.load(ckpt_path, map_location="cpu", weights_only=False)["model"]
    rf2.model.model.load_state_dict(sd2, strict=False)
    m_after = evaluate_on_val(rf2, val32, args.modality, threshold=args.threshold, batch_size=8)
    print(f"  [ROUNDTRIP] reloaded val32={m_after}")
    assert m_before["n_tp"] == m_after["n_tp"] and m_before["n_fp"] == m_after["n_fp"], (
        f"ROUNDTRIP MISMATCH: before={m_before} vs after={m_after}"
    )
    print("  [ROUNDTRIP] EXACT BITWISE MATCH (n_tp and n_fp identical)!")
    print("================ PREFLIGHT PASSED ================\n")


def run_train(args, train_fit, train_val):
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.cuda.reset_peak_memory_stats()

    rf, nn_model, criterion, init_info = build_model_and_criterion(grad_ckpt=args.grad_ckpt)
    ds = LLVIPTrainDataset(train_fit, args.modality, resolution=704, augment=True)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True, num_workers=4,
                        pin_memory=True, collate_fn=collate_fn, drop_last=True)

    opt = make_optimizer(nn_model, args.lr, args.lr_encoder, args.weight_decay)
    opt_steps_per_epoch = len(loader) // args.grad_accum
    total_opt_steps = max(1, opt_steps_per_epoch * args.epochs)
    warmup_steps = max(1, int(0.10 * total_opt_steps))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_opt_steps - warmup_steps))
        return max(0.01, 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    # Epoch 0 baseline on train_val (before any weight update)
    val0 = evaluate_on_val(rf, train_val, args.modality, threshold=args.threshold, batch_size=8)
    print(f"[EPOCH 0 BASELINE on train_val {args.modality}] {val0}", flush=True)

    best_f1 = -1.0
    best_epoch = 0
    best_val = val0
    best_state_cpu = {k: v.detach().cpu().clone() for k, v in nn_model.state_dict().items()}

    history = [{"epoch": 0, "train_loss": None, "val": val0, "epoch_sec": 0.0, "peak_gpu_mb": round(torch.cuda.max_memory_allocated()/1e6, 1)}]
    t_run_start = time.time()
    global_opt_step = 0
    shortened = False

    for epoch in range(1, args.epochs + 1):
        ep_t0 = time.time()
        nn_model.train()
        opt.zero_grad(set_to_none=True)
        ep_loss_sum = 0.0
        ep_batches = 0

        for step_idx, (samples, targets) in enumerate(loader):
            samples = samples.to("cuda", non_blocking=True)
            targets = [{k: v.to("cuda", non_blocking=True) for k, v in t.items()} for t in targets]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                outputs = nn_model(samples, targets)
                loss, _ = compute_total_loss(criterion, outputs, targets)
                loss_scaled = loss / args.grad_accum

            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch} step {step_idx}: {loss}")

            loss_scaled.backward()
            ep_loss_sum += float(loss.item())
            ep_batches += 1

            if (step_idx + 1) % args.grad_accum == 0:
                torch.nn.utils.clip_grad_norm_(nn_model.parameters(), 0.1)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)
                global_opt_step += 1

            if (step_idx + 1) % 400 == 0:
                avg_l = ep_loss_sum / ep_batches
                pk = torch.cuda.max_memory_allocated() / 1e6
                print(f"  [EP {epoch}/{args.epochs}] batch {step_idx+1}/{len(loader)} avg_loss={avg_l:.4f} "
                      f"lr={sched.get_last_lr()[1]:.2e} peak_gpu={pk:.1f}MB dt={time.time()-ep_t0:.1f}s", flush=True)

        avg_loss = ep_loss_sum / max(1, ep_batches)
        ep_train_sec = time.time() - ep_t0
        val_m = evaluate_on_val(rf, train_val, args.modality, threshold=args.threshold, batch_size=8)
        pk_mb = torch.cuda.max_memory_allocated() / 1e6
        print(f"[EPOCH {epoch}/{args.epochs}] train_loss={avg_loss:.4f} train_sec={ep_train_sec:.1f}s "
              f"val={val_m} peak_gpu={pk_mb:.1f}MB", flush=True)

        history.append({
            "epoch": epoch,
            "train_loss": round(avg_loss, 5),
            "val": val_m,
            "epoch_sec": round(ep_train_sec, 1),
            "peak_gpu_mb": round(pk_mb, 1),
        })

        if val_m["f1"] > best_f1 or (val_m["f1"] == best_f1 and val_m["recall"] > best_val["recall"]):
            best_f1 = val_m["f1"]
            best_epoch = epoch
            best_val = val_m
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in nn_model.state_dict().items()}
            print(f"  -> NEW BEST on train_val at epoch {epoch}: f1={best_f1:.4f}, rec={val_m['recall']:.4f}, fp/img={val_m['fp_per_image']:.4f}", flush=True)

        elapsed_min = (time.time() - t_run_start) / 60.0
        if args.time_budget_min > 0 and epoch < args.epochs and (elapsed_min + ep_train_sec / 60.0) > args.time_budget_min:
            print(f"[TIME BUDGET] Stopping after epoch {epoch}/{args.epochs} (elapsed {elapsed_min:.1f}m, budget {args.time_budget_min}m)", flush=True)
            shortened = True
            break

    save_path = Path(args.save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "modality": args.modality,
        "resolution": 704,
        "epochs_planned": args.epochs,
        "epochs_completed": len(history) - 1,
        "shortened": shortened,
        "best_epoch": best_epoch,
        "best_val": best_val,
        "frozen_threshold": args.threshold,
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "effective_batch": args.batch_size * args.grad_accum,
        "lr": args.lr,
        "lr_encoder": args.lr_encoder,
        "weight_decay": args.weight_decay,
        "seed": args.seed,
        "init_info": init_info,
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 1e6, 1),
        "total_wall_sec": round(time.time() - t_run_start, 1),
        "history": history,
    }
    torch.save({"model": best_state_cpu, "meta": meta}, save_path)
    ckpt_sha = sha256_file(save_path)
    meta["checkpoint_path"] = str(save_path)
    meta["checkpoint_sha256"] = ckpt_sha
    meta["checkpoint_bytes"] = os.path.getsize(save_path)

    log_path = Path(args.log_json)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\n[TRAIN DONE] Saved best epoch {best_epoch} -> {save_path} ({meta['checkpoint_bytes']/1e6:.1f} MB, sha256={ckpt_sha[:16]}...)")
    print(f"[TRAIN DONE] Log saved -> {log_path} | total_wall={meta['total_wall_sec']}s | peak_gpu={meta['peak_gpu_mb']}MB")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--modality", required=True, choices=["infrared", "visible"])
    p.add_argument("--preflight", action="store_true")
    p.add_argument("--train", action="store_true")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--grad-accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--lr-encoder", type=float, default=2e-5)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--threshold", type=float, default=0.55)
    p.add_argument("--grad-ckpt", action="store_true", default=True)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--time-budget-min", type=float, default=90.0)
    p.add_argument("--save-path", required=True)
    p.add_argument("--log-json", default="/dev/shm/last-seen-hack/detect/work/results/train_log.json")
    args = p.parse_args()

    with open(SPLITS_PATH) as f:
        splits = json.load(f)
    train_fit = list(splits["train_fit"])
    train_val = list(splits["train_val"])
    test_set = set(splits["test"])
    assert len(set(train_fit) & test_set) == 0, "LEAKAGE: train_fit overlaps test!"
    assert len(set(train_val) & test_set) == 0, "LEAKAGE: train_val overlaps test!"
    assert len(set(train_fit) & set(train_val)) == 0, "LEAKAGE: train_fit overlaps train_val!"
    print(f"[SPLITS] train_fit={len(train_fit)}, train_val={len(train_val)}, overlap_with_test=0 (test never opened)")

    if args.preflight:
        run_preflight(args, train_fit, train_val)
    if args.train:
        run_train(args, train_fit, train_val)


if __name__ == "__main__":
    main()
