"""Blind query-side counterfactual view renderer for query_exp.

ISOLATION CONTRACT:
- Must NEVER import common.py or reference any frozen test-condition constants
  (DIM, DIM_STRONG, gain, gamma, blur_sigma, read_noise, shot_noise).
- Uses ONLY unlabeled gallery summary statistics (est_h, est_luma_mean,
  est_luma_std, est_noise_ratio) and generic physics-inspired priors.
"""
import math
import numpy as np
import torch
import torch.nn.functional as F

MODEL_H, MODEL_W = 256, 128
LUMA_W = (0.299, 0.587, 0.114)


def _gauss_blur_local(x, sigma):
    if sigma <= 0.0:
        return x
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-(t ** 2) / (2.0 * sigma * sigma))
    k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode="replicate")
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def to_model_norm(x, size=(MODEL_H, MODEL_W), mean=0.5, std=0.5):
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
    if isinstance(mean, (tuple, list)):
        m = x.new_tensor(mean)[None, :, None, None]
        s = x.new_tensor(std)[None, :, None, None]
        return (x - m) / s
    return (x - mean) / std


def estimate_gallery_stats(pre_imgs):
    """Estimate unlabeled camera statistics strictly from gallery crops (float [0,1], N,3,H,W)."""
    assert pre_imgs.ndim == 4 and pre_imgs.shape[1] == 3
    h = int(pre_imgs.shape[2])
    luma = (
        LUMA_W[0] * pre_imgs[:, 0:1]
        + LUMA_W[1] * pre_imgs[:, 1:2]
        + LUMA_W[2] * pre_imgs[:, 2:3]
    )
    mean_luma = float(luma.mean().item())
    std_luma = float(luma.std().item())
    # High-frequency residual std as blind noise proxy
    smooth = F.avg_pool2d(F.pad(luma, (1, 1, 1, 1), mode="replicate"), 3, stride=1)
    resid = luma - smooth
    noise_ratio = float(resid.std().item())
    chroma = (pre_imgs.max(dim=1).values - pre_imgs.min(dim=1).values).mean().item()
    return {
        "est_h": h,
        "est_luma_mean": mean_luma,
        "est_luma_std": std_luma,
        "est_noise_ratio": noise_ratio,
        "est_chroma": float(chroma),
        "is_monochrome": bool(chroma < 0.015),
    }


def estimate_clean_gamma_curve(train_u8, gammas):
    """Compute population mean(luma ** gamma) on unlabeled clean training crops."""
    x = torch.from_numpy(train_u8).float() / 255.0
    luma = LUMA_W[0] * x[..., 0] + LUMA_W[1] * x[..., 1] + LUMA_W[2] * x[..., 2]
    luma = luma.clamp(1e-6, 1.0)
    out = {}
    for g in gammas:
        out[round(float(g), 4)] = float((luma ** float(g)).mean().item())
    return out


def segment_garment_regions(x_rgb, k=4, iters=5):
    """Fast deterministic batched soft k-means in (R, G, B, 0.5*y) on GPU/CPU.

    x_rgb: (B, 3, H, W) float in [0, 1].
    Returns soft weights W: (B, k, H, W) and per-region chroma weight: (B, k, 1, 1).
    """
    b, _, h, w = x_rgb.shape
    ys = torch.linspace(0.0, 1.0, h, device=x_rgb.device, dtype=x_rgb.dtype)
    y_grid = (0.5 * ys).view(1, 1, h, 1).expand(b, 1, h, w)
    feat = torch.cat([x_rgb, y_grid], dim=1).reshape(b, 4, h * w)  # (B, 4, P)

    # Deterministic vertical strip initialization (head, upper, lower, legs/bg)
    y_fracs = [0.12, 0.34, 0.62, 0.86][:k]
    x_mid = w // 2
    init_idx = [min(h - 1, max(0, int(f * h))) * w + x_mid for f in y_fracs]
    centers = feat[:, :, init_idx].transpose(1, 2).contiguous()  # (B, K, 4)

    for _ in range(iters):
        # dist2: (B, K, P)
        dist2 = ((feat[:, None, :, :] - centers[:, :, :, None]) ** 2).sum(dim=2)
        assign = F.softmax(-dist2 / 0.035, dim=1)  # (B, K, P)
        denom = assign.sum(dim=2, keepdim=True).clamp_min(1e-5)  # (B, K, 1)
        centers = torch.bmm(assign, feat.transpose(1, 2)) / denom  # (B, K, 4)

    dist2 = ((feat[:, None, :, :] - centers[:, :, :, None]) ** 2).sum(dim=2)
    weights = F.softmax(-dist2 / 0.035, dim=1).view(b, k, h, w)

    # Per-region chromaticity from RGB centroid spread
    c_rgb = centers[:, :, :3]
    chroma = (c_rgb.max(dim=2).values - c_rgb.min(dim=2).values)  # (B, K)
    chroma_w = (0.25 + 0.75 * (chroma / 0.25).clamp(0.0, 1.0)).view(b, k, 1, 1)
    return weights, chroma_w


def build_view_schedule(M=32, k_regions=4, seed=20260413):
    """Fixed deterministic physics-based counterfactual schedule for M views."""
    rng = np.random.default_rng(seed)
    # Include canonical luma + R/G/B-leaning views + Dirichlet spectral mixes
    weights = rng.dirichlet([1.2, 1.2, 1.2], size=M).astype(np.float32)
    weights[0] = np.array([0.299, 0.587, 0.114], dtype=np.float32)
    weights[1] = np.array([0.85, 0.10, 0.05], dtype=np.float32)
    weights[2] = np.array([0.10, 0.80, 0.10], dtype=np.float32)
    weights[3] = np.array([0.10, 0.15, 0.75], dtype=np.float32)

    gammas = rng.uniform(1.35, 2.45, size=M).astype(np.float32)
    blurs = rng.uniform(0.30, 1.10, size=M).astype(np.float32)
    luma_mults = rng.uniform(0.80, 1.20, size=M).astype(np.float32)
    noise_mults = rng.uniform(0.45, 1.35, size=M).astype(np.float32)
    # Uniform log-albedo offsets in [-1, 1] per region
    albedo_u = rng.uniform(-1.0, 1.0, size=(M, k_regions)).astype(np.float32)
    # Keep first 4 canonical views with zero albedo distortion so mean stays anchored
    albedo_u[:4, :] = 0.0

    return {
        "M": M,
        "k_regions": k_regions,
        "weights": weights,
        "gammas": gammas,
        "blurs": blurs,
        "luma_mults": luma_mults,
        "noise_mults": noise_mults,
        "albedo_u": albedo_u,
    }


def render_single_gray(u8_batch, est_h, model_size=(MODEL_H, MODEL_W), mean=0.5, std=0.5):
    """Arm A1: single deterministic height-matched luma grayscale query."""
    x = u8_batch.permute(0, 3, 1, 2).float() / 255.0
    if est_h < x.shape[2]:
        x = F.interpolate(x, size=(est_h, max(1, est_h // 2)), mode="area")
    y = LUMA_W[0] * x[:, 0:1] + LUMA_W[1] * x[:, 1:2] + LUMA_W[2] * x[:, 2:3]
    y3 = y.repeat(1, 3, 1, 1)
    return to_model_norm(y3, size=model_size, mean=mean, std=std)


def render_counterfactual_views(
    u8_batch,
    stats,
    schedule,
    clean_gamma_ref,
    s_albedo=0.35,
    seed_offset=0,
    model_size=(MODEL_H, MODEL_W),
    mean=0.5,
    std=0.5,
):
    """Render M simulated night/NIR views for a batch of B query crops.

    Returns tensor of shape (B, M, 3, model_H, model_W).
    """
    dev = u8_batch.device
    x = u8_batch.permute(0, 3, 1, 2).float() / 255.0
    est_h = int(stats["est_h"])
    if est_h < x.shape[2]:
        x_low = F.interpolate(x, size=(est_h, max(1, est_h // 2)), mode="area")
    else:
        x_low = x

    M = schedule["M"]
    k_reg = schedule["k_regions"]
    if s_albedo > 0.0:
        reg_w, chroma_w = segment_garment_regions(x_low, k=k_reg, iters=5)
    else:
        reg_w, chroma_w = None, None

    est_luma = max(0.02, float(stats["est_luma_mean"]))
    # Calibrate noise scale from blind Laplacian residual std
    base_noise = max(0.005, min(0.08, float(stats["est_noise_ratio"]) * 0.65))

    gen = torch.Generator(device=dev)
    gen.manual_seed(900001 + int(seed_offset) * 10007)

    views = []
    for m in range(M):
        w_rgb = schedule["weights"][m]
        y = w_rgb[0] * x_low[:, 0:1] + w_rgb[1] * x_low[:, 1:2] + w_rgb[2] * x_low[:, 2:3]

        if s_albedo > 0.0:
            a_vec = torch.tensor(
                np.exp(s_albedo * schedule["albedo_u"][m]),
                device=dev,
                dtype=y.dtype,
            ).view(1, k_reg, 1, 1)
            eff_a = 1.0 + (a_vec - 1.0) * chroma_w  # (B, K, 1, 1)
            gain_map = (reg_w * eff_a).sum(dim=1, keepdim=True)
            y = (y * gain_map).clamp(0.0, 1.0)

        y = _gauss_blur_local(y, float(schedule["blurs"][m]))

        gm = float(schedule["gammas"][m])
        ref_pop = clean_gamma_ref[round(gm, 4)]
        gain = (est_luma * float(schedule["luma_mults"][m])) / max(ref_pop, 1e-4)
        y = gain * (y.clamp(1e-6, 1.0) ** gm)

        n_sc = base_noise * float(schedule["noise_mults"][m])
        sig = torch.sqrt((0.5 * n_sc) ** 2 + (n_sc ** 2) * y.clamp(0.0, 1.0))
        y = y + sig * torch.randn(y.shape, generator=gen, device=dev, dtype=y.dtype)
        y = torch.round(y.clamp(0.0, 1.0) * 255.0) / 255.0
        y3 = y.repeat(1, 3, 1, 1)
        views.append(to_model_norm(y3, size=model_size, mean=mean, std=std))

    # (M, B, 3, H, W) -> (B, M, 3, H, W)
    return torch.stack(views, dim=1)
