"""POST-HOC robustness check (PLAN Revision 3, written after seed-1 B-A exceeded the 15-mAP alarm).
Night-like corruptions that run B NEVER saw in training, to test whether B learned night robustness or only its own transforms.
Same Market protocol and metric code as eval_xmodal.py's Market path (cross-checked against eval_reid.py)."""
import argparse, json, os, sys, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True); ap.add_argument('--name', required=True)
ap.add_argument('--heights', default='48,64,128')
args = ap.parse_args()
C.gpu_setup(); dev = 'cuda'
SELF = C.sha256(os.path.abspath(__file__))


def motion_blur(x, k=5):
    w = torch.ones(3, 1, 1, k, device=x.device) / k
    return F.conv2d(F.pad(x, (k // 2, k // 2, 0, 0), mode='replicate'), w, groups=3)


def sodium(x, gen):
    """Sodium street lamp: linear (no gamma) darkening 0.30, orange cast, horizontal motion blur, flat Gaussian noise, 8-bit."""
    x = motion_blur(x) * 0.30 * torch.tensor([1.0, 0.75, 0.35], device=x.device).view(1, 3, 1, 1)
    x = x + 0.03 * torch.randn(x.shape, generator=gen, device=x.device)
    return torch.round(x.clamp(0, 1) * 255) / 255


def ir_illum(x, gen):
    """IR-illuminator-like: mean of G and B channels (not seen in training: B saw R, G, B singly and luma),
    contrast halved around the mean, blur sigma 1.2, noise 0.03, 8-bit."""
    y = 0.5 * (x[:, 1:2] + x[:, 2:3])
    y = (y - y.mean(dim=(2, 3), keepdim=True)) * 0.5 + y.mean(dim=(2, 3), keepdim=True)
    y = C._gauss_blur(y, 1.2) + 0.03 * torch.randn(y.shape, generator=gen, device=x.device)
    return (torch.round(y.clamp(0, 1) * 255) / 255).repeat(1, 3, 1, 1)


def dim_jpeg_like(x, gen):
    """Underexposed then auto-gained by the camera: gamma 2.4 gain 0.25, noise, 8-bit, then x3 digital gain (noise amplified)."""
    x = 0.25 * x.clamp(0, 1) ** 2.4
    x = x + torch.sqrt(0.01 ** 2 + 0.03 ** 2 * x) * torch.randn(x.shape, generator=gen, device=x.device)
    x = torch.round(x.clamp(0, 1) * 255) / 255
    return (x * 3.0).clamp(0, 1)


HELD = {'heldout_sodium': sodium, 'heldout_ir_illum': ir_illum, 'heldout_dim_gain': dim_jpeg_like}

net, info = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'), args.ckpt)
net = net.to(dev).eval()
d = np.load(os.path.join(C.SHM, 'data', 'test.npz'))
keep = d['g_pids'] != -1
gp, gc = torch.from_numpy(d['g_pids'][keep]).to(dev), torch.from_numpy(d['g_cams'][keep]).to(dev)
qp, qc = torch.from_numpy(d['q_pids']).to(dev), torch.from_numpy(d['q_cams']).to(dev)


@torch.no_grad()
def feats(u8, fn, h, seed):
    gen = torch.Generator(device=dev); out, lum = [], []
    for bi, s in enumerate(range(0, len(u8), 256)):
        gen.manual_seed(seed + bi * 100003)
        x = torch.from_numpy(u8[s:s + 256]).to(dev).permute(0, 3, 1, 2).float() / 255
        x = C.to_height(x, h)
        if fn is not None:
            x = fn(x, gen)
        lum.append(C.gray(x)[:, 0].mean(dim=(1, 2)).cpu())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            out.append(F.normalize(net(C.to_model(x)).float(), dim=1))
    return torch.cat(out), float(torch.cat(lum).mean())


qf, _ = feats(d['q_imgs'], None, 128, 7)
res = dict(name=args.name, ckpt=args.ckpt, ckpt_sha256=info['ckpt_sha256'], eval_heldout_sha256=SELF,
           label='POST-HOC (PLAN Revision 3)', cells={})
os.makedirs(os.path.join(C.SHM, 'results', args.name, 'perquery_heldout'), exist_ok=True)
for ci, (cn, fn) in enumerate(HELD.items()):
    for h in [int(v) for v in args.heights.split(',')]:
        gf, lum = feats(d['g_imgs'][keep], fn, h, 777 + 1000003 * (ci + 1) + h)
        APs, hits = [], []
        for s in range(0, len(qf), 256):
            sim = qf[s:s + 256] @ gf.T
            inv = (gp[None] == qp[s:s + 256, None]) & (gc[None] == qc[s:s + 256, None])
            pos = (gp[None] == qp[s:s + 256, None]) & ~inv
            order = torch.argsort(sim.masked_fill(inv, float('-inf')), 1, descending=True)
            m = torch.gather(pos, 1, order).float(); cum = m.cumsum(1)
            rk = torch.arange(1, m.shape[1] + 1, device=dev).float()
            APs.append(((cum / rk) * m).sum(1).div(m.sum(1)).cpu().numpy()); hits.append(m[:, 0].cpu().numpy())
        APs, hits = np.concatenate(APs), np.concatenate(hits)
        cell = f'{cn}_{h}'
        res['cells'][cell] = dict(mAP=float(APs.mean() * 100), rank1=float(hits.mean() * 100), gallery_mean_luma=lum)
        np.savez(os.path.join(C.SHM, 'results', args.name, 'perquery_heldout', cell + '.npz'), AP=APs, rank1_hit=hits, q_pid=d['q_pids'])
        print(cell, res['cells'][cell], flush=True)
json.dump(res, open(os.path.join(C.SHM, 'results', args.name, 'heldout.json'), 'w'), indent=1)
