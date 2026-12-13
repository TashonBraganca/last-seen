"""End-to-end experiment runner for Last Seen query_exp (six-arm ladder).

Stages:
  preflight : leak checks, algebra check, SHA-256 verification, clean_128 baseline gate
  val       : tune hyperparameters strictly on Market train (train_fit + val_eval)
  test      : run locked six-arm ladder on sealed Market test + nir_garment_48 + clean_128 + train_cal check
  llvip     : secondary LLVIP 7-sequence visible-thermal stability check
"""
import argparse
import ast
import collections
import hashlib
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

WORK_DIR = os.environ.get("LAST_SEEN_WORK_DIR", "artifacts")
EXP_ROOT = os.path.join(WORK_DIR, "query_exp")
CODE_DIR = Path(__file__).resolve().parent
SPLIT_INFO = Path("results/query_exp/train_val_split.json")
DATA_DIR = os.path.join(EXP_ROOT, "data")
WEIGHT_DIR = os.path.join(EXP_ROOT, "weights")
RES_DIR = os.path.join(EXP_ROOT, "results")

sys.path.insert(0, os.path.join(EXP_ROOT, "CLIP-ReID"))
sys.path.insert(0, str(CODE_DIR.parent / "reid"))

import common as C  # noqa: E402
import gallery_transforms as GT  # noqa: E402
import renderer as R  # noqa: E402
import scoring as S  # noqa: E402

BS_FIXED = 256
EXPECTED_SHA = {
    "MSMT17_clipreid_ViT-B-16_60.pth": "9974ef57c418e8c88e59581f66f3f53fbe02f879311f7438009f84fd150b1c63",
    "ViT-B-16.pt": "5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f",
}
DECISION_CELLS = [
    ("dim_gray", 48),
    ("dim_gray", 64),
    ("dim_nir", 48),
    ("dim_nir", 64),
]
M_VIEWS = 32


def setup_gpu():
    torch.cuda.set_per_process_memory_fraction(12.0 / 40.0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def check_renderer_isolation():
    """AST check: renderer.py must not import common.py or reference frozen test constants."""
    path = os.path.join(CODE_DIR, "renderer.py")
    src = open(path, "r").read()
    tree = ast.parse(src)
    forbidden_imports = {"common", "gallery_transforms"}
    forbidden_names = {"DIM", "DIM_STRONG", "blur_sigma", "read_noise", "shot_noise"}
    found_imports, found_names = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in forbidden_imports:
                    found_imports.append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module and node.module.split(".")[0] in forbidden_imports:
                found_imports.append(node.module)
        elif isinstance(node, ast.Name):
            if node.id in forbidden_names:
                found_names.append(node.id)
    assert not found_imports, f"Forbidden imports in renderer.py: {found_imports}"
    assert not found_names, f"Forbidden constants in renderer.py: {found_names}"
    return {
        "renderer_sha256": C.sha256(path),
        "forbidden_imports": found_imports,
        "forbidden_names": found_names,
        "passed": True,
    }


def build_train_splits():
    """Deterministic identity-disjoint split of Market train into val_eval (100), train_fit (451), train_cal (200)."""
    split_info = json.loads(SPLIT_INFO.read_text())
    val_ids = sorted(int(x) for x in split_info["val_ids"])
    fit_pool = sorted(int(x) for x in split_info["fit_ids"])
    assert len(val_ids) == 100 and len(fit_pool) == 651
    assert set(val_ids).isdisjoint(fit_pool)

    rng = np.random.default_rng(413)
    perm = rng.permutation(fit_pool).tolist()
    train_fit_ids = sorted(perm[:451])
    train_cal_ids = sorted(perm[451:])
    assert len(train_fit_ids) == 451 and len(train_cal_ids) == 200
    assert set(train_fit_ids).isdisjoint(train_cal_ids)
    assert set(train_fit_ids).isdisjoint(val_ids)
    assert set(train_cal_ids).isdisjoint(val_ids)
    return {
        "val_ids": val_ids,
        "train_fit_ids": train_fit_ids,
        "train_cal_ids": train_cal_ids,
    }


def make_val_query_gallery(train_data, val_ids):
    """Exact market.py:split_validation() rule on the 100 val_ids."""
    pids, cams = train_data["pids"], train_data["cams"]
    by_id = collections.defaultdict(list)
    for idx in np.flatnonzero(np.isin(pids, val_ids)):
        by_id[int(pids[idx])].append(int(idx))
    q_idx, g_idx = [], []
    for indices in by_id.values():
        by_cam = collections.defaultdict(list)
        for idx in indices:
            by_cam[int(cams[idx])].append(idx)
        for c_indices in by_cam.values():
            if len(by_cam) < 2 or len(c_indices) < 2:
                g_idx.extend(c_indices)
                continue
            q_idx.append(c_indices[0])
            end = min(3, len(c_indices) - 1)
            # Keep same gallery exclusion of support crops as market.py
            g_idx.extend(c_indices[end:])
    q_idx = np.array(sorted(q_idx), dtype=np.int64)
    g_idx = np.array(sorted(g_idx), dtype=np.int64)
    assert len(set(q_idx.tolist()) & set(g_idx.tolist())) == 0
    return q_idx, g_idx


def sample_balanced_fit_indices(train_data, train_fit_ids, per_id=4, seed=413):
    """Sample up to per_id crops per identity from train_fit_ids (balanced across all 451 IDs)."""
    pids = train_data["pids"]
    rng = np.random.default_rng(seed)
    by_id = collections.defaultdict(list)
    for idx in np.flatnonzero(np.isin(pids, train_fit_ids)):
        by_id[int(pids[idx])].append(int(idx))
    chosen = []
    for pid in sorted(by_id.keys()):
        arr = np.array(by_id[pid], dtype=np.int64)
        k = min(per_id, len(arr))
        picks = rng.choice(arr, size=k, replace=False)
        chosen.extend(picks.tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def load_clip_reid(dev="cuda"):
    clip_pt = os.path.join(WEIGHT_DIR, "ViT-B-16.pt")
    ckpt = os.path.join(WEIGHT_DIR, "MSMT17_clipreid_ViT-B-16_60.pth")
    sha_clip = C.sha256(clip_pt)
    sha_ckpt = C.sha256(ckpt)
    assert sha_clip == EXPECTED_SHA["ViT-B-16.pt"], f"ViT-B-16.pt sha mismatch: {sha_clip}"
    assert sha_ckpt == EXPECTED_SHA["MSMT17_clipreid_ViT-B-16_60.pth"], f"ckpt sha mismatch: {sha_ckpt}"
    model, load_info = C.load_reid(clip_pt, ckpt)
    model = model.to(dev).eval()
    return model, load_info


@torch.no_grad()
def extract_standard(model, imgs, cond, h, seed_base, dev="cuda", pids=None):
    """Extract frozen features and collect unlabeled pre-resize gallery stats."""
    feats = []
    pre_list = []
    gen = torch.Generator(device=dev)
    for bi, s in enumerate(range(0, len(imgs), BS_FIXED)):
        gen.manual_seed(seed_base + bi * 100003)
        u8 = torch.from_numpy(imgs[s:s + BS_FIXED]).to(dev)
        if cond == "nir_garment":
            assert pids is not None
            x, pre = GT.make_nir_garment_gallery_view(u8, pids[s:s + BS_FIXED], h, gen, C)
        else:
            x, pre = C.make_view(u8, cond, h, gen)
        pre_list.append(pre.float().cpu())
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model(x)
        feats.append(F.normalize(f.float(), dim=1).cpu())
    feats = torch.cat(feats, dim=0)
    pre_all = torch.cat(pre_list, dim=0)
    stats = R.estimate_gallery_stats(pre_all)
    return feats, stats


@torch.no_grad()
def extract_single_gray(model, imgs, est_h, dev="cuda"):
    feats = []
    for s in range(0, len(imgs), BS_FIXED):
        u8 = torch.from_numpy(imgs[s:s + BS_FIXED]).to(dev)
        x = R.render_single_gray(u8, est_h)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model(x)
        feats.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def extract_m_views(model, imgs, stats, schedule, clean_gamma_ref, s_albedo, seed_base, dev="cuda"):
    """Extract (N, M, D) unit-normalized view features in bounded GPU memory (8 crops x 32 = 256/pass)."""
    M = schedule["M"]
    q_bs = max(1, BS_FIXED // M)  # 8 queries -> 256 views per forward pass
    out = []
    for bi, s in enumerate(range(0, len(imgs), q_bs)):
        u8 = torch.from_numpy(imgs[s:s + q_bs]).to(dev)
        b = len(u8)
        views = R.render_counterfactual_views(
            u8, stats, schedule, clean_gamma_ref, s_albedo=s_albedo, seed_offset=seed_base + bi
        )  # (B, M, 3, H, W)
        flat = views.reshape(b * M, 3, views.shape[3], views.shape[4])
        with torch.autocast("cuda", dtype=torch.bfloat16):
            f = model(flat)
        f = F.normalize(f.float(), dim=1).reshape(b, M, -1).cpu()
        out.append(f)
    return torch.cat(out, dim=0)


def stage_preflight():
    t0 = time.time()
    print("=== STAGE: PREFLIGHT & BASELINE GATE ===", flush=True)
    setup_gpu()
    iso = check_renderer_isolation()
    print("Isolation check:", iso, flush=True)
    alg = S.verify_closed_form_algebra()
    print("Closed-form algebra check:", alg, flush=True)

    splits = build_train_splits()
    tr = np.load(os.path.join(DATA_DIR, "train.npz"))
    te = np.load(os.path.join(DATA_DIR, "test.npz"))
    train_ids = set(tr["pids"].tolist())
    test_ids = (set(te["q_pids"].tolist()) | set(te["g_pids"].tolist())) - {-1, 0}
    assert train_ids.isdisjoint(test_ids), "Train/test ID overlap!"
    assert set(splits["val_ids"]).issubset(train_ids)
    assert set(splits["train_fit_ids"]).issubset(train_ids)
    assert set(splits["train_cal_ids"]).issubset(train_ids)

    model, load_info = load_clip_reid("cuda")

    # Reproduce exact clean_128 baseline from eval_reid.py
    q_imgs, q_pids, q_cams = te["q_imgs"], te["q_pids"], te["q_cams"]
    g_keep = te["g_pids"] != -1
    g_imgs, g_pids, g_cams = te["g_imgs"][g_keep], te["g_pids"][g_keep], te["g_cams"][g_keep]

    qf, _ = extract_standard(model, q_imgs, "clean", 128, 7)
    gf, g_stats = extract_standard(model, g_imgs, "clean", 128, 1000003 * (C.CONDITIONS.index("clean") + 1) + 128)
    res = S.evaluate_cosine(qf.cuda(), gf.cuda(), q_pids, q_cams, g_pids, g_cams)
    r1, mp, h10 = res["rank1_pct"], res["mAP"], res["hit10_pct"]
    print(f"[BASELINE GATE clean_128] rank1={r1:.2f} (ref 75.33) mAP={mp:.2f} (ref 50.28) hit10={h10:.2f}", flush=True)
    dr1 = abs(r1 - 75.33)
    dmap = abs(mp - 50.28)
    passed = bool(dr1 <= 0.50 and dmap <= 0.50)
    peak_gb = torch.cuda.max_memory_allocated() / 1e9
    out = {
        "isolation_check": iso,
        "algebra_check": alg,
        "load_info": {k: v for k, v in load_info.items() if k != "missing"},
        "splits": {k: len(v) for k, v in splits.items()},
        "train_test_id_overlap": 0,
        "baseline_clean_128": {
            "rank1": r1,
            "mAP": mp,
            "hit10": h10,
            "ref_rank1": 75.33,
            "ref_mAP": 50.28,
            "abs_diff_rank1": dr1,
            "abs_diff_mAP": dmap,
            "passed": passed,
        },
        "peak_gpu_gb": peak_gb,
        "secs": round(time.time() - t0, 1),
    }
    json.dump(out, open(os.path.join(RES_DIR, "preflight_and_baseline.json"), "w"), indent=2)
    print(f"Peak GPU GB: {peak_gb:.2f}, secs: {out['secs']}", flush=True)
    assert passed, f"Baseline reproduction gate FAILED! dr1={dr1:.3f}, dmap={dmap:.3f}"
    print("PREFLIGHT & BASELINE GATE PASSED.", flush=True)


def stage_val():
    t0 = time.time()
    print("=== STAGE: VALIDATION TUNING (TRAIN ONLY, TEST SEALED) ===", flush=True)
    setup_gpu()
    splits = build_train_splits()
    tr = np.load(os.path.join(DATA_DIR, "train.npz"))
    q_idx, g_idx = make_val_query_gallery(tr, splits["val_ids"])
    fit_idx = sample_balanced_fit_indices(tr, splits["train_fit_ids"], per_id=4, seed=413)

    vq_imgs, vq_pids, vq_cams = tr["imgs"][q_idx], tr["pids"][q_idx], tr["cams"][q_idx]
    vg_imgs, vg_pids, vg_cams = tr["imgs"][g_idx], tr["pids"][g_idx], tr["cams"][g_idx]
    fit_imgs = tr["imgs"][fit_idx]
    print(f"val_eval: {len(vq_imgs)} queries ({len(set(vq_pids))} IDs), {len(vg_imgs)} gallery; train_fit sample: {len(fit_imgs)} crops ({len(splits['train_fit_ids'])} IDs)", flush=True)

    model, _ = load_clip_reid("cuda")
    schedule = R.build_view_schedule(M=M_VIEWS, k_regions=4, seed=20260413)
    clean_gamma_ref = R.estimate_clean_gamma_curve(fit_imgs, schedule["gammas"])

    # Clean query baseline (B0)
    vq_clean, _ = extract_standard(model, vq_imgs, "clean", 128, 701)

    # Extract gallery for the 4 validation decision cells + historical train_fit gallery mean + A1
    val_cells = {}
    for ci, (cond, h) in enumerate(DECISION_CELLS):
        cname = f"{cond}_{h}"
        seed_g = 2000003 * (ci + 1) + h
        vg_f, stats = extract_standard(model, vg_imgs, cond, h, seed_g)
        fit_g_f, _ = extract_standard(model, fit_imgs, cond, h, seed_g + 50000)
        vq_a1 = extract_single_gray(model, vq_imgs, stats["est_h"])

        b0 = S.evaluate_cosine(vq_clean.cuda(), vg_f.cuda(), vq_pids, vq_cams, vg_pids, vg_cams)
        a1 = S.evaluate_cosine(vq_a1.cuda(), vg_f.cuda(), vq_pids, vq_cams, vg_pids, vg_cams)
        print(f"[VAL {cname}] stats={stats['est_luma_mean']:.3f}/{stats['est_noise_ratio']:.3f} B0={b0['mAP']:.2f} (H10={b0['hit10_pct']:.2f}) A1={a1['mAP']:.2f} (H10={a1['hit10_pct']:.2f})", flush=True)
        val_cells[cname] = {
            "cond": cond,
            "h": h,
            "stats": stats,
            "vg_f": vg_f,
            "mu_g_hist": fit_g_f.mean(dim=0, keepdim=True),
            "b0": b0,
            "a1": a1,
        }

    # Sweep s_albedo in {0.0, 0.35}
    s_albedo_results = {}
    for s_alb in [0.0, 0.35]:
        print(f"--- Sweeping s_albedo={s_alb} ---", flush=True)
        cell_views = {}
        a2_maps, a3_maps, a3h_maps = [], [], []
        for ci, (cond, h) in enumerate(DECISION_CELLS):
            cname = f"{cond}_{h}"
            st = val_cells[cname]["stats"]
            vg_f = val_cells[cname]["vg_f"].cuda()
            mu_g_cur = vg_f.mean(dim=0, keepdim=True)
            mu_g_hist = val_cells[cname]["mu_g_hist"].cuda()

            fit_v = extract_m_views(model, fit_imgs, st, schedule, clean_gamma_ref, s_alb, seed_base=10000 * (ci + 1))
            vq_v = extract_m_views(model, vq_imgs, st, schedule, clean_gamma_ref, s_alb, seed_base=50000 * (ci + 1))

            fit_mean = S.unit(fit_v.mean(dim=1))
            mu_ref_q = fit_mean.mean(dim=0, keepdim=True).cuda()
            vq_mean = S.unit(vq_v.mean(dim=1)).cuda()

            a2 = S.evaluate_cosine(vq_mean, vg_f, vq_pids, vq_cams, vg_pids, vg_cams)
            qc = S.unit(vq_mean - mu_ref_q)
            gc = S.unit(vg_f - mu_g_cur)
            gc_hist = S.unit(vg_f - mu_g_hist)
            a3 = S.evaluate_cosine(qc, gc, vq_pids, vq_cams, vg_pids, vg_cams)
            a3h = S.evaluate_cosine(qc, gc_hist, vq_pids, vq_cams, vg_pids, vg_cams)

            a2_maps.append(a2["mAP"])
            a3_maps.append(a3["mAP"])
            a3h_maps.append(a3h["mAP"])
            print(f"  [{cname}] s_alb={s_alb} A2={a2['mAP']:.2f} (H10={a2['hit10_pct']:.2f}) A3={a3['mAP']:.2f} (H10={a3['hit10_pct']:.2f}) A3_hist={a3h['mAP']:.2f}", flush=True)

            evals, evecs = S.fit_global_covariance(fit_v.cuda())
            U_loc, eig_loc = S.compute_local_subspaces(vq_v.cuda(), max_k=31)
            cell_views[cname] = {
                "qc": qc.cpu(),
                "gc": gc.cpu(),
                "evals": evals.cpu(),
                "evecs": evecs.cpu(),
                "U_loc": U_loc.cpu(),
                "eig_loc": eig_loc.cpu(),
                "a2_mAP": a2["mAP"],
                "a3_mAP": a3["mAP"],
                "a3h_mAP": a3h["mAP"],
                "a2_h10": a2["hit10_pct"],
                "a3_h10": a3["hit10_pct"],
            }

        s_albedo_results[str(s_alb)] = {
            "mean_a2_mAP": float(np.mean(a2_maps)),
            "mean_a3_mAP": float(np.mean(a3_maps)),
            "mean_a3h_mAP": float(np.mean(a3h_maps)),
            "cells": cell_views,
        }

    # Select s_albedo strictly by highest 4-cell A3 validation mAP
    best_s_alb = max([0.0, 0.35], key=lambda s: s_albedo_results[str(s)]["mean_a3_mAP"])
    print(f"Selected s_albedo={best_s_alb} (A3 val 4-cell mAP: 0.0->{s_albedo_results['0.0']['mean_a3_mAP']:.2f}, 0.35->{s_albedo_results['0.35']['mean_a3_mAP']:.2f})", flush=True)
    chosen_cells = s_albedo_results[str(best_s_alb)]["cells"]

    # Grid search A4_rank_k, A4_full, A5 on the chosen s_albedo
    lam_grid = [1.0, 3.0, 10.0, 30.0, 100.0, 300.0, 1000.0]
    kg_grid = [8, 16, 32]
    kq_grid = [4, 8, 16, 31]

    grid_a4_k = []
    for k in kg_grid:
        for lam in lam_grid:
            maps, h10s = [], []
            for cond, h in DECISION_CELLS:
                c = chosen_cells[f"{cond}_{h}"]
                qp = S.apply_global_projector(c["qc"].cuda(), c["evals"].cuda(), c["evecs"].cuda(), lam, k=k)
                gp = S.apply_global_projector(c["gc"].cuda(), c["evals"].cuda(), c["evecs"].cuda(), lam, k=k)
                r = S.evaluate_cosine(qp, gp, vq_pids, vq_cams, vg_pids, vg_cams)
                maps.append(r["mAP"])
                h10s.append(r["hit10_pct"])
            grid_a4_k.append({"k": k, "lam": lam, "mean_mAP": float(np.mean(maps)), "mean_hit10": float(np.mean(h10s))})
    best_a4_k = max(grid_a4_k, key=lambda x: x["mean_mAP"])

    grid_a4_full = []
    for lam in lam_grid:
        maps, h10s = [], []
        for cond, h in DECISION_CELLS:
            c = chosen_cells[f"{cond}_{h}"]
            qp = S.apply_global_projector(c["qc"].cuda(), c["evals"].cuda(), c["evecs"].cuda(), lam, k=None)
            gp = S.apply_global_projector(c["gc"].cuda(), c["evals"].cuda(), c["evecs"].cuda(), lam, k=None)
            r = S.evaluate_cosine(qp, gp, vq_pids, vq_cams, vg_pids, vg_cams)
            maps.append(r["mAP"])
            h10s.append(r["hit10_pct"])
        grid_a4_full.append({"lam": lam, "mean_mAP": float(np.mean(maps)), "mean_hit10": float(np.mean(h10s))})
    best_a4_full = max(grid_a4_full, key=lambda x: x["mean_mAP"])

    grid_a5 = []
    for k in kq_grid:
        for lam in lam_grid:
            maps, h10s = [], []
            for cond, h in DECISION_CELLS:
                c = chosen_cells[f"{cond}_{h}"]
                r = S.evaluate_local_qsnp(
                    c["qc"].cuda(), c["gc"].cuda(), c["U_loc"], c["eig_loc"], lam, k,
                    vq_pids, vq_cams, vg_pids, vg_cams, batch=128
                )
                maps.append(r["mAP"])
                h10s.append(r["hit10_pct"])
            grid_a5.append({"k": k, "lam": lam, "mean_mAP": float(np.mean(maps)), "mean_hit10": float(np.mean(h10s))})
    best_a5 = max(grid_a5, key=lambda x: x["mean_mAP"])

    # Shuffle null check on val_eval (dim_gray_48)
    rng_shuf = np.random.default_rng(999)
    shuf_pids = rng_shuf.permutation(vq_pids)
    c0 = chosen_cells["dim_gray_48"]
    # Keep valid queries only for shuffled check
    shuf_res = S.evaluate_cosine(c0["qc"].cuda(), c0["gc"].cuda(), shuf_pids, vq_cams, vg_pids, vg_cams)
    print(f"[SHUFFLE NULL CHECK dim_gray_48] shuffled mAP={shuf_res['mAP']:.2f}% (must be < 3.0%)", flush=True)
    assert shuf_res["mAP"] < 3.0, f"Shuffle null check failed: {shuf_res['mAP']}"

    print(f"BEST VAL A4_rank_k: {best_a4_k}", flush=True)
    print(f"BEST VAL A4_full  : {best_a4_full}", flush=True)
    print(f"BEST VAL A5_local : {best_a5}", flush=True)

    summary = {
        "n_val_queries": int(len(vq_pids)),
        "n_val_ids": int(len(set(vq_pids.tolist()))),
        "n_val_gallery": int(len(vg_pids)),
        "n_train_fit_crops": int(len(fit_imgs)),
        "n_train_fit_ids": int(len(splits["train_fit_ids"])),
        "selected": {
            "s_albedo": float(best_s_alb),
            "a4_rank_k": best_a4_k,
            "a4_full": best_a4_full,
            "a5": best_a5,
        },
        "s_albedo_comparison": {
            str(k): {
                "mean_a2_mAP": v["mean_a2_mAP"],
                "mean_a3_mAP": v["mean_a3_mAP"],
                "mean_a3h_mAP": v["mean_a3h_mAP"],
                "per_cell": {
                    cn: {mk: mv for mk, mv in cv.items() if mk.endswith("mAP") or mk.endswith("h10")}
                    for cn, cv in v["cells"].items()
                },
            }
            for k, v in s_albedo_results.items()
        },
        "val_baselines": {
            cn: {
                "B0_mAP": v["b0"]["mAP"],
                "B0_hit10": v["b0"]["hit10_pct"],
                "A1_mAP": v["a1"]["mAP"],
                "A1_hit10": v["a1"]["hit10_pct"],
            }
            for cn, v in val_cells.items()
        },
        "grid_a4_rank_k": grid_a4_k,
        "grid_a4_full": grid_a4_full,
        "grid_a5": grid_a5,
        "shuffle_null_check": {"cell": "dim_gray_48", "shuffled_mAP": shuf_res["mAP"], "passed": bool(shuf_res["mAP"] < 3.0)},
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "secs": round(time.time() - t0, 1),
    }
    json.dump(summary, open(os.path.join(RES_DIR, "val_selection.json"), "w"), indent=2)
    print(f"Saved val_selection.json in {summary['secs']}s (peak GPU {summary['peak_gpu_gb']:.2f} GB).", flush=True)


def run_train_cal_conformal_check(model, tr, splits, schedule, clean_gamma_ref, sel):
    """Run disjoint train_cal (200 IDs: 120 cal / 80 eval) split-conformal coverage sanity check."""
    cal_ids = sorted(splits["train_cal_ids"])
    rng = np.random.default_rng(413)
    perm = rng.permutation(cal_ids)
    fit_half = set(perm[:120].tolist())
    eval_half = set(perm[120:].tolist())
    assert fit_half.isdisjoint(eval_half)

    # Build query/gallery inside train_cal
    q_idx, g_idx = make_val_query_gallery(tr, cal_ids)
    q_imgs, q_pids, q_cams = tr["imgs"][q_idx], tr["pids"][q_idx], tr["cams"][q_idx]
    g_imgs, g_pids, g_cams = tr["imgs"][g_idx], tr["pids"][g_idx], tr["cams"][g_idx]

    fit_idx = sample_balanced_fit_indices(tr, splits["train_fit_ids"], per_id=4, seed=413)
    fit_imgs = tr["imgs"][fit_idx]

    q_clean, _ = extract_standard(model, q_imgs, "clean", 128, 801)
    out = {}
    for ci, (cond, h) in enumerate([("dim_gray", 48), ("dim_nir", 48)]):
        cname = f"{cond}_{h}"
        gf, stats = extract_standard(model, g_imgs, cond, h, 3000003 * (ci + 1) + h)
        fit_v = extract_m_views(model, fit_imgs, stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=80000 * (ci + 1))
        q_v = extract_m_views(model, q_imgs, stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=90000 * (ci + 1))
        mu_ref_q = S.unit(fit_v.mean(dim=1)).mean(dim=0, keepdim=True).cuda()
        mu_g = gf.cuda().mean(dim=0, keepdim=True)
        q_mean = S.unit(q_v.mean(dim=1)).cuda()
        qc = S.unit(q_mean - mu_ref_q)
        gc = S.unit(gf.cuda() - mu_g)
        evals, evecs = S.fit_global_covariance(fit_v.cuda())
        qp_full = S.apply_global_projector(qc, evals, evecs, sel["a4_full"]["lam"], k=None)
        gp_full = S.apply_global_projector(gc, evals, evecs, sel["a4_full"]["lam"], k=None)

        cell_cal = {}
        for arm_name, qf_a, gf_a in [("B0", q_clean.cuda(), gf.cuda()), ("A3", qc, gc), ("A4_full", qp_full, gp_full)]:
            sim = (qf_a @ gf_a.T).cpu().numpy()
            # Compute per-query max genuine score and valid gallery scores
            max_gen = np.zeros(len(q_pids), dtype=np.float32)
            valid_masks = []
            for i in range(len(q_pids)):
                inv = (g_pids == q_pids[i]) & (g_cams == q_cams[i])
                pos = (g_pids == q_pids[i]) & (~inv)
                max_gen[i] = sim[i, pos].max()
                valid_masks.append(~inv)
            # Fit 90% split-conformal quantile (alpha=0.10) on one query per fit_half ID
            fit_scores = []
            for pid in sorted(fit_half):
                rows = np.flatnonzero(q_pids == pid)
                if len(rows):
                    fit_scores.append(max_gen[rows[0]])
            fit_scores = np.array(fit_scores)
            n_cal = len(fit_scores)
            q_level = np.floor((n_cal + 1) * 0.10) / n_cal
            thresh = float(np.quantile(fit_scores, max(0.0, min(1.0, q_level))))
            # Evaluate on eval_half
            covs, sizes = [], []
            for i in range(len(q_pids)):
                if q_pids[i] in eval_half:
                    covs.append(float(max_gen[i] >= thresh))
                    sizes.append(int((sim[i, valid_masks[i]] >= thresh).sum()))
            cell_cal[arm_name] = {
                "threshold": thresh,
                "n_cal_ids": int(n_cal),
                "n_eval_queries": int(len(covs)),
                "eval_coverage": float(np.mean(covs)),
                "mean_list_size": float(np.mean(sizes)),
                "gallery_size": int(len(g_pids)),
            }
        out[cname] = cell_cal
    return out


def stage_test():
    t0 = time.time()
    print("=== STAGE: SEALED MARKET-1501 TEST EVALUATION ===", flush=True)
    setup_gpu()
    sel_doc = json.loads(open(os.path.join(RES_DIR, "val_selection.json")).read())
    sel = sel_doc["selected"]
    print("Frozen validation selection:", json.dumps(sel), flush=True)

    splits = build_train_splits()
    tr = np.load(os.path.join(DATA_DIR, "train.npz"))
    te = np.load(os.path.join(DATA_DIR, "test.npz"))
    fit_idx = sample_balanced_fit_indices(tr, splits["train_fit_ids"], per_id=4, seed=413)
    fit_imgs = tr["imgs"][fit_idx]

    q_imgs, q_pids, q_cams = te["q_imgs"], te["q_pids"], te["q_cams"]
    g_keep = te["g_pids"] != -1
    g_imgs, g_pids, g_cams = te["g_imgs"][g_keep], te["g_pids"][g_keep], te["g_cams"][g_keep]
    assert len(q_pids) == 3368 and len(g_pids) == 15913

    model, load_info = load_clip_reid("cuda")
    schedule = R.build_view_schedule(M=M_VIEWS, k_regions=4, seed=20260413)
    clean_gamma_ref = R.estimate_clean_gamma_curve(fit_imgs, schedule["gammas"])

    perq_dir = os.path.join(RES_DIR, "perquery")
    os.makedirs(perq_dir, exist_ok=True)

    # Clean query features (B0) - exact eval_reid.py seed=7
    qf_clean, _ = extract_standard(model, q_imgs, "clean", 128, 7)

    test_cells_spec = DECISION_CELLS + [("nir_garment", 48)]
    arms_order = ["B0", "A1", "A2", "A3", "A3_hist", "A4_rank_k", "A4_full", "A5"]

    all_cell_results = {}
    per_query_store = {}  # cell -> arm -> dict(AP, rank1, hit10)
    saved_64_for_forced_clean = None

    for ci, (cond, h) in enumerate(test_cells_spec):
        tc = time.time()
        cname = f"{cond}_{h}"
        print(f"\n--- Evaluating sealed test cell: {cname} ---", flush=True)
        if cond in C.CONDITIONS:
            seed_g = 1000003 * (C.CONDITIONS.index(cond) + 1) + h
        else:
            seed_g = 1000003 * 11 + h

        gf, stats = extract_standard(model, g_imgs, cond, h, seed_g, pids=g_pids)
        fit_gf, _ = extract_standard(model, fit_imgs, cond, h, seed_g + 77777, pids=tr["pids"][fit_idx])
        print(f"[{cname}] gallery stats: {stats}", flush=True)

        # Arm A1: single height-matched grayscale query
        qf_a1 = extract_single_gray(model, q_imgs, stats["est_h"])

        # M=32 simulated night/NIR views for train_fit and test queries (strictly blind to test constants)
        fit_v = extract_m_views(
            model, fit_imgs, stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=110000 * (ci + 1)
        )
        q_v = extract_m_views(
            model, q_imgs, stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=220000 * (ci + 1)
        )

        # Fit train_fit references and global covariance
        mu_ref_q = S.unit(fit_v.mean(dim=1)).mean(dim=0, keepdim=True).cuda()
        mu_g_cur = gf.cuda().mean(dim=0, keepdim=True)
        mu_g_hist = fit_gf.cuda().mean(dim=0, keepdim=True)
        evals_g, evecs_g = S.fit_global_covariance(fit_v.cuda())

        # Local per-query subspaces from the exact same 32 views
        U_loc, eig_loc = S.compute_local_subspaces(q_v.cuda(), max_k=31)

        # Query representations
        q_mean = S.unit(q_v.mean(dim=1)).cuda()
        del fit_v, q_v
        torch.cuda.empty_cache()
        qc = S.unit(q_mean - mu_ref_q)
        gc = S.unit(gf.cuda() - mu_g_cur)
        gc_hist = S.unit(gf.cuda() - mu_g_hist)

        if cname == "dim_gray_64":
            saved_64_for_forced_clean = {
                "evals_g": evals_g.cpu(),
                "evecs_g": evecs_g.cpu(),
                "U_loc": U_loc.cpu(),
                "eig_loc": eig_loc.cpu(),
            }

        # Evaluate all arms on the exact same frozen gallery G
        arm_evals = {}
        arm_evals["B0"] = S.evaluate_cosine(qf_clean.cuda(), gf.cuda(), q_pids, q_cams, g_pids, g_cams)
        arm_evals["A1"] = S.evaluate_cosine(qf_a1.cuda(), gf.cuda(), q_pids, q_cams, g_pids, g_cams)
        arm_evals["A2"] = S.evaluate_cosine(q_mean, gf.cuda(), q_pids, q_cams, g_pids, g_cams)
        arm_evals["A3"] = S.evaluate_cosine(qc, gc, q_pids, q_cams, g_pids, g_cams)
        arm_evals["A3_hist"] = S.evaluate_cosine(qc, gc_hist, q_pids, q_cams, g_pids, g_cams)

        qp_k = S.apply_global_projector(qc, evals_g, evecs_g, sel["a4_rank_k"]["lam"], k=sel["a4_rank_k"]["k"])
        gp_k = S.apply_global_projector(gc, evals_g, evecs_g, sel["a4_rank_k"]["lam"], k=sel["a4_rank_k"]["k"])
        arm_evals["A4_rank_k"] = S.evaluate_cosine(qp_k, gp_k, q_pids, q_cams, g_pids, g_cams)

        qp_full = S.apply_global_projector(qc, evals_g, evecs_g, sel["a4_full"]["lam"], k=None)
        gp_full = S.apply_global_projector(gc, evals_g, evecs_g, sel["a4_full"]["lam"], k=None)
        arm_evals["A4_full"] = S.evaluate_cosine(qp_full, gp_full, q_pids, q_cams, g_pids, g_cams)

        arm_evals["A5"] = S.evaluate_local_qsnp(
            qc, gc, U_loc, eig_loc, sel["a5"]["lam"], sel["a5"]["k"],
            q_pids, q_cams, g_pids, g_cams, batch=128
        )

        # Save per-query outputs and compute per-cell bootstrap CIs
        per_query_store[cname] = {}
        cell_summary = {"stats": stats, "arms": {}, "paired_deltas": {}, "secs": round(time.time() - tc, 1)}
        for arm in arms_order:
            r = arm_evals[arm]
            np.savez(
                os.path.join(perq_dir, f"{cname}__{arm}.npz"),
                q_index=np.arange(len(q_pids)),
                q_pid=q_pids,
                q_cam=q_cams,
                AP=r["AP"],
                rank1=r["rank1"],
                hit10=r["hit10"],
            )
            per_query_store[cname][arm] = {"AP": r["AP"], "rank1": r["rank1"], "hit10": r["hit10"]}
            cell_summary["arms"][arm] = {
                "mAP": S.identity_bootstrap(r["AP"], q_pids),
                "rank1": S.identity_bootstrap(r["rank1"], q_pids),
                "hit10": S.identity_bootstrap(r["hit10"], q_pids),
                "score_var": float(r["score_var"]),
            }
            print(
                f"  [{cname} | {arm:9s}] R1={r['rank1_pct']:5.2f}  mAP={r['mAP']:5.2f}  Hit@10={r['hit10_pct']:5.2f}  var={r['score_var']:.5f}",
                flush=True,
            )

        # Key paired deltas within cell
        pairs = [
            ("A1_vs_B0", "A1", "B0"),
            ("A2_vs_A1", "A2", "A1"),
            ("A3_vs_A2", "A3", "A2"),
            ("A3_vs_A1", "A3", "A1"),
            ("A3_vs_B0", "A3", "B0"),
            ("A3_hist_vs_A2", "A3_hist", "A2"),
            ("A4_rank_k_vs_A3", "A4_rank_k", "A3"),
            ("A4_full_vs_A3", "A4_full", "A3"),
            ("A5_vs_A3", "A5", "A3"),
            ("A5_vs_A4_full", "A5", "A4_full"),
            ("A5_vs_A4_rank_k", "A5", "A4_rank_k"),
        ]
        for pname, b_arm, a_arm in pairs:
            cell_summary["paired_deltas"][pname] = {
                "mAP": S.paired_delta_bootstrap(arm_evals[b_arm]["AP"], arm_evals[a_arm]["AP"], q_pids),
                "rank1": S.paired_delta_bootstrap(arm_evals[b_arm]["rank1"], arm_evals[a_arm]["rank1"], q_pids),
                "hit10": S.paired_delta_bootstrap(arm_evals[b_arm]["hit10"], arm_evals[a_arm]["hit10"], q_pids),
            }
        all_cell_results[cname] = cell_summary

    # Daytime safety check: clean_128 (regime-gated vs forced 64px weighting stress test)
    print("\n--- Evaluating daytime safety cell: clean_128 ---", flush=True)
    gf_c128, stats_c128 = extract_standard(model, g_imgs, "clean", 128, 1000003 * (C.CONDITIONS.index("clean") + 1) + 128)
    c128_b0 = S.evaluate_cosine(qf_clean.cuda(), gf_c128.cuda(), q_pids, q_cams, g_pids, g_cams)
    # Forced stress test: apply dim_gray_64 A4_full, A4_rank_k, and A5 onto clean_128 embeddings
    ev64 = saved_64_for_forced_clean["evals_g"].cuda()
    ec64 = saved_64_for_forced_clean["evecs_g"].cuda()
    c128_forced_a4k = S.evaluate_cosine(
        S.apply_global_projector(qf_clean.cuda(), ev64, ec64, sel["a4_rank_k"]["lam"], k=sel["a4_rank_k"]["k"]),
        S.apply_global_projector(gf_c128.cuda(), ev64, ec64, sel["a4_rank_k"]["lam"], k=sel["a4_rank_k"]["k"]),
        q_pids, q_cams, g_pids, g_cams,
    )
    c128_forced_a4f = S.evaluate_cosine(
        S.apply_global_projector(qf_clean.cuda(), ev64, ec64, sel["a4_full"]["lam"], k=None),
        S.apply_global_projector(gf_c128.cuda(), ev64, ec64, sel["a4_full"]["lam"], k=None),
        q_pids, q_cams, g_pids, g_cams,
    )
    c128_forced_a5 = S.evaluate_local_qsnp(
        qf_clean.cuda(), gf_c128.cuda(),
        saved_64_for_forced_clean["U_loc"], saved_64_for_forced_clean["eig_loc"],
        sel["a5"]["lam"], sel["a5"]["k"],
        q_pids, q_cams, g_pids, g_cams, batch=128,
    )
    for arm_tag, rr in [
        ("B0_and_regime_gated", c128_b0),
        ("forced_A4_rank_k", c128_forced_a4k),
        ("forced_A4_full", c128_forced_a4f),
        ("forced_A5", c128_forced_a5),
    ]:
        np.savez(
            os.path.join(perq_dir, f"clean_128__{arm_tag}.npz"),
            q_index=np.arange(len(q_pids)), q_pid=q_pids, q_cam=q_cams,
            AP=rr["AP"], rank1=rr["rank1"], hit10=rr["hit10"],
        )
        print(f"  [clean_128 | {arm_tag:20s}] R1={rr['rank1_pct']:5.2f}  mAP={rr['mAP']:5.2f}  Hit@10={rr['hit10_pct']:5.2f}", flush=True)

    clean_128_summary = {
        "stats": stats_c128,
        "regime_gated_monochrome_detected": stats_c128["is_monochrome"],
        "B0_and_regime_gated": {
            "mAP": S.identity_bootstrap(c128_b0["AP"], q_pids),
            "rank1": S.identity_bootstrap(c128_b0["rank1"], q_pids),
            "hit10": S.identity_bootstrap(c128_b0["hit10"], q_pids),
        },
        "forced_A4_rank_k": {
            "mAP": S.identity_bootstrap(c128_forced_a4k["AP"], q_pids),
            "delta_mAP_vs_B0": S.paired_delta_bootstrap(c128_forced_a4k["AP"], c128_b0["AP"], q_pids),
        },
        "forced_A4_full": {
            "mAP": S.identity_bootstrap(c128_forced_a4f["AP"], q_pids),
            "delta_mAP_vs_B0": S.paired_delta_bootstrap(c128_forced_a4f["AP"], c128_b0["AP"], q_pids),
        },
        "forced_A5": {
            "mAP": S.identity_bootstrap(c128_forced_a5["AP"], q_pids),
            "delta_mAP_vs_B0": S.paired_delta_bootstrap(c128_forced_a5["AP"], c128_b0["AP"], q_pids),
        },
    }

    # 4-cell primary decision aggregate (averaged per query BEFORE identity bootstrap)
    dec_names = [f"{c}_{h}" for c, h in DECISION_CELLS]
    dec_agg = {"arms": {}, "paired_deltas": {}}
    avg_q = {}
    for arm in arms_order:
        ap_avg = np.mean([per_query_store[cn][arm]["AP"] for cn in dec_names], axis=0)
        r1_avg = np.mean([per_query_store[cn][arm]["rank1"] for cn in dec_names], axis=0)
        h10_avg = np.mean([per_query_store[cn][arm]["hit10"] for cn in dec_names], axis=0)
        avg_q[arm] = {"AP": ap_avg, "rank1": r1_avg, "hit10": h10_avg}
        dec_agg["arms"][arm] = {
            "mAP": S.identity_bootstrap(ap_avg, q_pids),
            "rank1": S.identity_bootstrap(r1_avg, q_pids),
            "hit10": S.identity_bootstrap(h10_avg, q_pids),
        }

    for pname, b_arm, a_arm in [
        ("A1_vs_B0", "A1", "B0"),
        ("A2_vs_A1", "A2", "A1"),
        ("A3_vs_A2", "A3", "A2"),
        ("A3_vs_A1", "A3", "A1"),
        ("A3_vs_B0", "A3", "B0"),
        ("A3_hist_vs_A2", "A3_hist", "A2"),
        ("A4_rank_k_vs_A3", "A4_rank_k", "A3"),
        ("A4_full_vs_A3", "A4_full", "A3"),
        ("A5_vs_A3", "A5", "A3"),
        ("A5_vs_A4_full", "A5", "A4_full"),
        ("A5_vs_A4_rank_k", "A5", "A4_rank_k"),
    ]:
        dec_agg["paired_deltas"][pname] = {
            "mAP": S.paired_delta_bootstrap(avg_q[b_arm]["AP"], avg_q[a_arm]["AP"], q_pids),
            "rank1": S.paired_delta_bootstrap(avg_q[b_arm]["rank1"], avg_q[a_arm]["rank1"], q_pids),
            "hit10": S.paired_delta_bootstrap(avg_q[b_arm]["hit10"], avg_q[a_arm]["hit10"], q_pids),
        }

    # Evaluate locked verdict
    def passes_weighting(arm_key):
        d = dec_agg["paired_deltas"][f"{arm_key}_vs_A3"]
        dm = d["mAP"]["mean"]
        dm_lo = d["mAP"]["ci95"][0]
        dh = d["hit10"]["mean"]
        dh_lo = d["hit10"]["ci95"][0]
        return bool(dm >= 1.50 and dm_lo > 0.0 and dh > 0.0 and dh_lo > 0.0)

    pass_a4k = passes_weighting("A4_rank_k")
    pass_a4f = passes_weighting("A4_full")
    pass_a5 = passes_weighting("A5")
    best_a4 = "A4_full" if dec_agg["arms"]["A4_full"]["mAP"]["mean"] >= dec_agg["arms"]["A4_rank_k"]["mAP"]["mean"] else "A4_rank_k"
    d_a5_a4 = dec_agg["paired_deltas"][f"A5_vs_{best_a4}"]["mAP"]
    a5_beats_a4 = bool(d_a5_a4["mean"] > 0.0 and d_a5_a4["ci95"][0] > 0.0)

    verdict = {
        "A4_rank_k_passes": pass_a4k,
        "A4_full_passes": pass_a4f,
        "A5_passes": pass_a5,
        "any_weighting_passes": bool(pass_a4k or pass_a4f or pass_a5),
        "best_shared_arm": best_a4,
        "A5_beats_best_shared": a5_beats_a4,
        "solider_s_gate_open": bool(pass_a4k or pass_a4f or pass_a5),
        "recommended_arm": (
            "A5" if (pass_a5 and a5_beats_a4)
            else (best_a4 if (pass_a4f or pass_a4k) else "A3")
        ),
    }

    # Alarms check
    alarms = {
        "dim_nir_48_gain_over_25": bool((all_cell_results["dim_nir_48"]["arms"]["A5"]["mAP"]["mean"] - all_cell_results["dim_nir_48"]["arms"]["B0"]["mAP"]["mean"]) > 25.0),
        "weighting_gain_over_10": bool(max(
            dec_agg["paired_deltas"]["A4_rank_k_vs_A3"]["mAP"]["mean"],
            dec_agg["paired_deltas"]["A4_full_vs_A3"]["mAP"]["mean"],
            dec_agg["paired_deltas"]["A5_vs_A3"]["mAP"]["mean"],
        ) > 10.0),
        "clean_128_regime_gated_drift_gt_0_5": bool(stats_c128["is_monochrome"]),
        "any_alarm_triggered": False,
    }
    alarms["any_alarm_triggered"] = any(alarms.values())

    # Disjoint train_cal conformal check
    print("\n--- Running disjoint train_cal split-conformal coverage sanity check ---", flush=True)
    cal_check = run_train_cal_conformal_check(model, tr, splits, schedule, clean_gamma_ref, sel)

    out = {
        "backbone": "CLIP-ReID MSMT17 ViT-B/16",
        "load_info": {k: v for k, v in load_info.items() if k != "missing"},
        "val_selection": sel,
        "decision_cells_aggregate": dec_agg,
        "cells": all_cell_results,
        "clean_128": clean_128_summary,
        "verdict": verdict,
        "alarms": alarms,
        "train_cal_conformal_check": cal_check,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9,
        "secs": round(time.time() - t0, 1),
    }
    json.dump(out, open(os.path.join(RES_DIR, "test_results.json"), "w"), indent=2)

    print("\n=== 4-CELL PRIMARY DECISION SUMMARY ===", flush=True)
    for arm in arms_order:
        a = dec_agg["arms"][arm]
        print(
            f"  {arm:10s}: R1={a['rank1']['mean']:5.2f} [{a['rank1']['ci95'][0]:5.2f}, {a['rank1']['ci95'][1]:5.2f}]  "
            f"mAP={a['mAP']['mean']:5.2f} [{a['mAP']['ci95'][0]:5.2f}, {a['mAP']['ci95'][1]:5.2f}]  "
            f"Hit@10={a['hit10']['mean']:5.2f} [{a['hit10']['ci95'][0]:5.2f}, {a['hit10']['ci95'][1]:5.2f}]",
            flush=True,
        )
    print("\nVERDICT:", json.dumps(verdict, indent=2), flush=True)
    print("ALARMS:", json.dumps(alarms, indent=2), flush=True)
    print(f"Done in {out['secs']}s (peak GPU {out['peak_gpu_gb']:.2f} GB).", flush=True)


def stage_llvip():
    """Secondary LLVIP test stability diagnostic (sequences 19..24, 26; thermal LWIR, not NIR)."""
    t0 = time.time()
    print("=== STAGE: SECONDARY LLVIP TEST STABILITY CHECK ===", flush=True)
    setup_gpu()
    llvip_root = os.path.join(WORK_DIR, "detect", "data", "LLVIP")
    test_seqs = {"19", "20", "21", "22", "23", "24", "26"}
    vis_dir = os.path.join(llvip_root, "visible", "test")
    ir_dir = os.path.join(llvip_root, "infrared", "test")
    ann_dir = os.path.join(llvip_root, "Annotations")

    sel = json.loads(open(os.path.join(RES_DIR, "val_selection.json")).read())["selected"]
    splits = build_train_splits()
    tr = np.load(os.path.join(DATA_DIR, "train.npz"))
    fit_idx = sample_balanced_fit_indices(tr, splits["train_fit_ids"], per_id=4, seed=413)
    fit_imgs = tr["imgs"][fit_idx]

    # Collect valid person boxes (every 15th frame, height >= 80 px, non-overlapping)
    vis_crops, ir_crops, seq_ids, frame_ids = [], [], [], []
    files = sorted(f for f in os.listdir(vis_dir) if f.endswith(".jpg"))
    for fname in files:
        stem = fname[:-4]
        seq = stem[:2]
        if seq not in test_seqs:
            continue
        fnum = int(stem[2:]) if stem[2:].isdigit() else 0
        if fnum % 15 != 0:
            continue
        xml_path = os.path.join(ann_dir, stem + ".xml")
        ir_path = os.path.join(ir_dir, fname)
        if not (os.path.exists(xml_path) and os.path.exists(ir_path)):
            continue
        root = ET.parse(xml_path).getroot()
        boxes = []
        for obj in root.findall("object"):
            b = obj.find("bndbox")
            if b is None:
                continue
            x1, y1 = int(float(b.find("xmin").text)), int(float(b.find("ymin").text))
            x2, y2 = int(float(b.find("xmax").text)), int(float(b.find("ymax").text))
            if (y2 - y1) >= 80 and (x2 - x1) >= 24:
                boxes.append((x1, y1, x2, y2))
        if not boxes:
            continue
        im_v = Image.open(os.path.join(vis_dir, fname)).convert("RGB")
        im_i = Image.open(ir_path).convert("RGB")
        W, H = im_v.size
        for (x1, y1, x2, y2) in boxes:
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W, x2), min(H, y2)
            if (y2c - y1c) < 80 or (x2c - x1c) < 24:
                continue
            cv = np.asarray(im_v.crop((x1c, y1c, x2c, y2c)).resize((64, 128), Image.BILINEAR))
            ci_img = np.asarray(im_i.crop((x1c, y1c, x2c, y2c)).resize((64, 128), Image.BILINEAR))
            vis_crops.append(cv)
            ir_crops.append(ci_img)
            seq_ids.append(seq)
            frame_ids.append(stem)

    vis_crops = np.stack(vis_crops)
    ir_crops = np.stack(ir_crops)
    seq_ids = np.array(seq_ids)
    print(f"LLVIP test pairs: {len(vis_crops)} boxes across {len(set(seq_ids.tolist()))} sequences", flush=True)

    model, _ = load_clip_reid("cuda")
    schedule = R.build_view_schedule(M=M_VIEWS, k_regions=4, seed=20260413)
    clean_gamma_ref = R.estimate_clean_gamma_curve(fit_imgs, schedule["gammas"])

    res_out = {
        "note": "LLVIP infrared is thermal LWIR (8-14 um), not 850 nm active NIR. Descriptive sensor stability check only; bootstrapped across 7 sequence clusters.",
        "n_pairs": int(len(vis_crops)),
        "per_sequence_counts": {s: int((seq_ids == s).sum()) for s in sorted(test_seqs)},
        "heights": {},
    }

    for h in [48, 64]:
        # Extract thermal IR gallery at height h
        ir_f, ir_stats = extract_standard(model, ir_crops, "clean", h, 500001 + h)
        vis_b0, _ = extract_standard(model, vis_crops, "clean", 128, 600001 + h)
        vis_a1 = extract_single_gray(model, vis_crops, ir_stats["est_h"])

        fit_v = extract_m_views(model, fit_imgs, ir_stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=700000 + h)
        vis_v = extract_m_views(model, vis_crops, ir_stats, schedule, clean_gamma_ref, sel["s_albedo"], seed_base=750000 + h)

        mu_ref_q = S.unit(fit_v.mean(dim=1)).mean(dim=0, keepdim=True).cuda()
        mu_g = ir_f.cuda().mean(dim=0, keepdim=True)
        vis_a2 = S.unit(vis_v.mean(dim=1)).cuda()
        qc = S.unit(vis_a2 - mu_ref_q)
        gc = S.unit(ir_f.cuda() - mu_g)
        evals_g, evecs_g = S.fit_global_covariance(fit_v.cuda())
        qp_full = S.apply_global_projector(qc, evals_g, evecs_g, sel["a4_full"]["lam"], k=None)
        gp_full = S.apply_global_projector(gc, evals_g, evecs_g, sel["a4_full"]["lam"], k=None)
        U_loc, eig_loc = S.compute_local_subspaces(vis_v.cuda(), max_k=31)

        def eval_llvip_arm(sim_mat):
            # Per sequence: mean same-box cosine, mean unrelated same-sequence cosine, gap = same - unrelated
            seq_same, seq_unrel, seq_gap = [], [], []
            for s in sorted(test_seqs):
                idx = np.flatnonzero(seq_ids == s)
                sub = sim_mat[np.ix_(idx, idx)]
                n = len(idx)
                same = np.diag(sub).mean()
                mask = ~np.eye(n, dtype=bool)
                unrel = sub[mask].mean() if n > 1 else 0.0
                seq_same.append(float(same))
                seq_unrel.append(float(unrel))
                seq_gap.append(float(same - unrel))
            seq_gap = np.array(seq_gap)
            seq_same = np.array(seq_same)
            seq_unrel = np.array(seq_unrel)
            rng = np.random.default_rng(413)
            draws = rng.choice(len(seq_gap), size=(2000, len(seq_gap)), replace=True)
            gap_ci = np.quantile(seq_gap[draws].mean(axis=1), (0.025, 0.975)).tolist()
            return {
                "mean_same_cos": float(seq_same.mean()),
                "mean_unrel_cos": float(seq_unrel.mean()),
                "mean_gap": float(seq_gap.mean()),
                "gap_ci95_7seq": gap_ci,
                "per_seq_gap": {s: float(g) for s, g in zip(sorted(test_seqs), seq_gap)},
            }

        # Compute A5 similarity matrix in batches
        k_q, lam_q = sel["a5"]["k"], sel["a5"]["lam"]
        sim_a5_rows = []
        for sb in range(0, len(qc), 128):
            eb = min(len(qc), sb + 128)
            qcb = qc[sb:eb]
            Uk = U_loc[sb:eb, :k_q, :].cuda()
            ek = eig_loc[sb:eb, :k_q].cuda()
            gamma = (lam_q * ek) / (1.0 + lam_q * ek)
            uq = torch.einsum("bkd,bd->bk", Uk, qcb)
            ug = torch.einsum("bkd,gd->bkg", Uk, gc)
            num = (qcb @ gc.T) - torch.einsum("bk,bkg->bg", gamma * uq, ug)
            qn2 = (1.0 - (gamma * (uq ** 2)).sum(dim=1, keepdim=True)).clamp_min(1e-8)
            gn2 = (1.0 - torch.einsum("bk,bkg->bg", gamma, ug ** 2)).clamp_min(1e-8)
            sim_a5_rows.append((num * torch.rsqrt(qn2 * gn2)).cpu().numpy())
        sim_a5 = np.concatenate(sim_a5_rows, axis=0)

        h_res = {}
        for name, sm in [
            ("B0", (vis_b0.cuda() @ ir_f.cuda().T).cpu().numpy()),
            ("A1", (vis_a1.cuda() @ ir_f.cuda().T).cpu().numpy()),
            ("A2", (vis_a2 @ ir_f.cuda().T).cpu().numpy()),
            ("A3", (qc @ gc.T).cpu().numpy()),
            ("A4_full", (qp_full @ gp_full.T).cpu().numpy()),
            ("A5", sim_a5),
        ]:
            h_res[name] = eval_llvip_arm(sm)
            print(f"  [LLVIP h={h} | {name:7s}] same={h_res[name]['mean_same_cos']:.4f} unrel={h_res[name]['mean_unrel_cos']:.4f} gap={h_res[name]['mean_gap']:.4f} CI={h_res[name]['gap_ci95_7seq']}", flush=True)
        res_out["heights"][str(h)] = h_res

    res_out["secs"] = round(time.time() - t0, 1)
    json.dump(res_out, open(os.path.join(RES_DIR, "llvip_stability.json"), "w"), indent=2)
    print(f"Saved llvip_stability.json in {res_out['secs']}s.", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["preflight", "val", "test", "llvip"])
    args = ap.parse_args()
    os.makedirs(RES_DIR, exist_ok=True)
    if args.stage == "preflight":
        stage_preflight()
    elif args.stage == "val":
        stage_val()
    elif args.stage == "test":
        stage_test()
    elif args.stage == "llvip":
        stage_llvip()
