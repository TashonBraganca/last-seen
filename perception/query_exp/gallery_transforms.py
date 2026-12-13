"""Independent gallery transforms (including secondary garment-brightness stress cell)."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def _rgb_to_hsv(x):
    """x: (B, 3, H, W) float in [0, 1]. Returns H in [0, 6), S in [0, 1], V in [0, 1]."""
    r, g, b = x[:, 0], x[:, 1], x[:, 2]
    maxc = x.max(dim=1).values
    minc = x.min(dim=1).values
    delta = (maxc - minc).clamp_min(1e-6)
    s = torch.where(maxc > 1e-6, (maxc - minc) / maxc.clamp_min(1e-6), torch.zeros_like(maxc))
    h = torch.zeros_like(maxc)
    mask_r = (maxc == r) & (maxc > minc)
    mask_g = (maxc == g) & (maxc > minc) & (~mask_r)
    mask_b = (maxc == b) & (maxc > minc) & (~mask_r) & (~mask_g)
    h = torch.where(mask_r, ((g - b) / delta) % 6.0, h)
    h = torch.where(mask_g, ((b - r) / delta) + 2.0, h)
    h = torch.where(mask_b, ((r - g) / delta) + 4.0, h)
    return h, s, maxc


def _pid_hue_reflectance_table(pids_np, n_sectors=6, seed=777123):
    """Deterministic per-identity 850 nm reflectance factors per HSV hue sector.

    Same person wearing the same shirt gets the same unknown NIR reflectance across
    all cameras; different people with the same visible color can have different NIR
    dye reflectance (metamerism). Independent of renderer.py's k-means segmentation.
    """
    out = np.ones((len(pids_np), n_sectors), dtype=np.float32)
    for i, pid in enumerate(pids_np):
        # Distractors (pid == 0) get per-image seed so they don't all share one dye map
        key = int(pid) * 1009 + seed if int(pid) > 0 else (i + 50000) * 1009 + seed
        rng = np.random.default_rng(key)
        # Reflectance multiplier in [0.45, 1.70]
        out[i] = np.exp(rng.uniform(math.log(0.45), math.log(1.70), size=n_sectors)).astype(np.float32)
    return out


def make_nir_garment_gallery_view(u8_batch, pids_batch, h, gen, common_mod):
    """Independent secondary stress cell: HSV hue-sector NIR reflectance + dim optics/noise."""
    dev = u8_batch.device
    x = u8_batch.permute(0, 3, 1, 2).float() / 255.0
    x = common_mod.to_height(x, h)

    hue, sat, _ = _rgb_to_hsv(x)  # (B, H, W)
    n_sec = 6
    # Smooth circular weights across 6 hue sectors
    centers = torch.arange(n_sec, device=dev, dtype=x.dtype).view(1, n_sec, 1, 1) + 0.5
    diff = torch.abs(hue[:, None, :, :] - centers)
    circ_diff = torch.minimum(diff, 6.0 - diff)
    w_sec = F.softmax(-(circ_diff ** 2) / 0.35, dim=1)  # (B, 6, H, W)

    table = torch.from_numpy(_pid_hue_reflectance_table(pids_batch, n_sectors=n_sec)).to(dev)  # (B, 6)
    raw_factor = (w_sec * table[:, :, None, None]).sum(dim=1, keepdim=True)  # (B, 1, H, W)
    # Modulate by pixel saturation so neutral skin/hair/background shift much less than dyed garments
    sat_w = (sat[:, None, :, :] / 0.25).clamp(0.0, 1.0)
    eff_factor = 1.0 + (raw_factor - 1.0) * sat_w

    # Base NIR channel: red-heavy mix (0.75 R + 0.20 G + 0.05 B), modulated by unknown dye reflectance
    base_nir = (0.75 * x[:, 0:1] + 0.20 * x[:, 1:2] + 0.05 * x[:, 2:3]) * eff_factor
    base_nir = base_nir.clamp(0.0, 1.0).repeat(1, 3, 1, 1)

    # Apply frozen dim optics + noise, then take channel 0 to 3-channel monochrome
    dimmed = common_mod.dim(base_nir, common_mod.DIM, gen)
    pre = dimmed[:, 0:1].repeat(1, 3, 1, 1)
    return common_mod.to_model(pre), pre
