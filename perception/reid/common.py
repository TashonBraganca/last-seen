"""Shared by training and evaluation: model construction and the frozen image conditions.
Conditions are parameterised here once; PLAN.md records these values and their hash."""
import sys, os, hashlib, math
import torch
import torch.nn as nn
import torch.nn.functional as F

SHM = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'reid')
sys.path.insert(0, os.path.join(SHM, 'CLIP-ReID'))
from model.clip.model import build_model  # noqa: E402

GPU_FRACTION = 9.0 / 46.0
MODEL_H, MODEL_W = 256, 128
MEAN, STD = 0.5, 0.5

# ---------------- frozen condition parameters ----------------
DIM = dict(gain=0.45, gamma=2.0, blur_sigma=0.7, read_noise=0.015, shot_noise=0.04)
DIM_STRONG = dict(gain=0.20, gamma=2.0, blur_sigma=0.9, read_noise=0.02, shot_noise=0.05)
CONDITIONS = ['clean', 'dim', 'dim_strong', 'gray', 'nir_proxy', 'dim_gray', 'dim_nir']
HEIGHTS = [24, 32, 48, 64, 96, 128]
LUMA = (0.299, 0.587, 0.114)


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def gpu_setup():
    torch.cuda.set_per_process_memory_fraction(GPU_FRACTION)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def _gauss_blur(x, sigma):
    if sigma <= 0:
        return x
    r = max(1, int(math.ceil(2.5 * sigma)))
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t ** 2 / (2 * sigma ** 2)); k = k / k.sum()
    c = x.shape[1]
    x = F.pad(x, (r, r, r, r), mode='replicate')
    x = F.conv2d(x, k.view(1, 1, 1, -1).repeat(c, 1, 1, 1), groups=c)
    x = F.conv2d(x, k.view(1, 1, -1, 1).repeat(c, 1, 1, 1), groups=c)
    return x


def dim(x, p, gen):
    """x: float (B,3,H,W) in [0,1]. Optics blur, gamma darkening, sensor noise, 8-bit quantisation."""
    x = _gauss_blur(x, p['blur_sigma'])
    x = p['gain'] * x.clamp(0, 1) ** p['gamma']
    sig = torch.sqrt(p['read_noise'] ** 2 + (p['shot_noise'] ** 2) * x)
    x = x + sig * torch.randn(x.shape, generator=gen, device=x.device, dtype=x.dtype)
    return torch.round(x.clamp(0, 1) * 255) / 255


def gray(x):
    y = LUMA[0] * x[:, 0:1] + LUMA[1] * x[:, 1:2] + LUMA[2] * x[:, 2:3]
    return y.repeat(1, 3, 1, 1)


def channel(x, idx):
    """idx: (B,) long tensor of channel indices, or int."""
    if isinstance(idx, int):
        return x[:, idx:idx + 1].repeat(1, 3, 1, 1)
    sel = x.gather(1, idx.view(-1, 1, 1, 1).expand(-1, 1, x.shape[2], x.shape[3]))
    return sel.repeat(1, 3, 1, 1)


def apply_condition(x, cond, gen):
    if cond == 'clean':
        return x
    if cond == 'dim':
        return dim(x, DIM, gen)
    if cond == 'dim_strong':
        return dim(x, DIM_STRONG, gen)
    if cond == 'gray':
        return gray(x)
    if cond == 'nir_proxy':
        return channel(x, 0)
    if cond == 'dim_gray':
        return gray(dim(x, DIM, gen))
    if cond == 'dim_nir':
        return channel(dim(x, DIM, gen), 0)
    raise ValueError(cond)


def to_height(x, h):
    """Simulate a person h px tall: area-downsample native 128x64 crop to (h, h/2)."""
    if h >= x.shape[2]:
        return x
    return F.interpolate(x, size=(h, max(1, h // 2)), mode='area')


def to_model(x):
    x = F.interpolate(x, size=(MODEL_H, MODEL_W), mode='bilinear', align_corners=False)
    return (x - MEAN) / STD


def make_view(u8, cond, h, gen):
    """u8: uint8 (B,H,W,3) on GPU. Returns model-ready tensor and the pre-resize image (for luminance logs)."""
    x = u8.permute(0, 3, 1, 2).float() / 255
    x = to_height(x, h)
    x = apply_condition(x, cond, gen)
    return to_model(x), x


# ---------------- model ----------------
class ReIDNet(nn.Module):
    """CLIP-ReID image branch: ViT-B/16 visual encoder + BN necks. Test feature = cat(CLS, proj CLS) before BN."""

    def __init__(self, clip_pt, num_classes=0):
        super().__init__()
        try:
            sd = torch.jit.load(clip_pt, map_location='cpu').state_dict()
        except RuntimeError:
            sd = torch.load(clip_pt, map_location='cpu')
        h_res, w_res = (MODEL_H - 16) // 16 + 1, (MODEL_W - 16) // 16 + 1
        clip = build_model(sd, h_res, w_res, 16)
        self.image_encoder = clip.visual.float()
        del clip
        self.bottleneck = nn.BatchNorm1d(768); self.bottleneck.bias.requires_grad_(False)
        self.bottleneck_proj = nn.BatchNorm1d(512); self.bottleneck_proj.bias.requires_grad_(False)
        if num_classes:
            self.classifier = nn.Linear(768, num_classes, bias=False)
            self.classifier_proj = nn.Linear(512, num_classes, bias=False)
            nn.init.normal_(self.classifier.weight, std=0.001)
            nn.init.normal_(self.classifier_proj.weight, std=0.001)

    def forward(self, x):
        _, x12, xproj = self.image_encoder(x)
        f, fp = x12[:, 0], xproj[:, 0]
        if self.training:
            return f, fp, self.classifier(self.bottleneck(f)), self.classifier_proj(self.bottleneck_proj(fp))
        return torch.cat([f, fp], 1)


def load_reid(clip_pt, ckpt, num_classes=0, strict_backbone=True):
    """Load the CLIP-ReID checkpoint into the image branch; print matched / missing / unexpected keys."""
    m = ReIDNet(clip_pt, num_classes)
    sd = torch.load(ckpt, map_location='cpu')
    if 'state_dict' in sd and isinstance(sd['state_dict'], dict):
        sd = sd['state_dict']
    sd = {k.replace('module.', ''): v for k, v in sd.items()}
    own = m.state_dict()
    matched, shape_mismatch, unexpected = [], [], []
    for k, v in sd.items():
        if k in own:
            if own[k].shape == v.shape:
                own[k].copy_(v.float() if v.is_floating_point() else v); matched.append(k)
            else:
                shape_mismatch.append((k, tuple(v.shape), tuple(own[k].shape)))
        else:
            unexpected.append(k)
    missing = [k for k in own if k not in sd or k in [s[0] for s in shape_mismatch]]
    unexp_prefix = sorted(set(k.split('.')[0] for k in unexpected))
    info = dict(ckpt=ckpt, ckpt_sha256=sha256(ckpt), n_matched=len(matched), n_missing=len(missing),
                missing=missing, shape_mismatch=[list(map(str, s)) for s in shape_mismatch],
                n_unexpected=len(unexpected), unexpected_prefixes=unexp_prefix)
    print('[load_reid]', {k: v for k, v in info.items() if k != 'missing'}, 'missing:', missing[:10], flush=True)
    backbone_missing = [k for k in missing if k.startswith('image_encoder') or k.startswith('bottleneck')]
    if strict_backbone:
        assert not backbone_missing, f'backbone keys missing: {backbone_missing[:5]}'
    return m, info
