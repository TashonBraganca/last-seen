"""Fine-tune the CLIP-ReID MSMT17 image branch on Market-1501 TRAIN (fit IDs only; val IDs held out).
Arm A: standard augmentation. Arm B: same, plus night transforms on a random half of each batch.
Never reads test.npz. Never imports eval_reid. Same seed => same batch order and same standard
augmentation draws in A and B (separate RNG streams); the night-aug stream is drawn in both arms
but applied only in B."""
import argparse, json, os, sys, time, math
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--arm', choices=['A', 'B'], required=True)
ap.add_argument('--seed', type=int, default=1)
ap.add_argument('--epochs', type=int, default=12)
ap.add_argument('--lr', type=float, default=5e-6)
ap.add_argument('--head_lr_mult', type=float, default=10.0)
ap.add_argument('--P', type=int, default=16)
ap.add_argument('--K', type=int, default=4)
ap.add_argument('--max_steps', type=int, default=0, help='preflight: stop after N steps')
ap.add_argument('--overfit_one_batch', type=int, default=0)
ap.add_argument('--out', required=True)
args = ap.parse_args()

C.gpu_setup()
dev = 'cuda'
torch.manual_seed(args.seed); np.random.seed(args.seed)
os.makedirs(args.out, exist_ok=True)
log = open(os.path.join(args.out, 'train_log.jsonl'), 'a')

def L(**kw):
    kw['t'] = round(time.time() - T0, 1)
    print(json.dumps(kw), flush=True); log.write(json.dumps(kw) + '\n'); log.flush()

T0 = time.time()
split = json.load(open(os.path.join(C.SHM, 'results', 'train_val_split.json')))
d = np.load(os.path.join(C.SHM, 'data', 'train.npz'))
imgs, pids, cams = d['imgs'], d['pids'], d['cams']
fit_ids, val_ids = set(split['fit_ids']), set(split['val_ids'])
assert not (fit_ids & val_ids)
fit_mask = np.isin(pids, list(fit_ids)); val_mask = np.isin(pids, list(val_ids))
label_of = {p: i for i, p in enumerate(sorted(fit_ids))}
tr_imgs = torch.from_numpy(imgs[fit_mask]).to(dev)          # uint8 on GPU
tr_lab = np.array([label_of[p] for p in pids[fit_mask]])
va_imgs, va_pids, va_cams = imgs[val_mask], pids[val_mask], cams[val_mask]
L(event='data', n_fit_imgs=int(fit_mask.sum()), n_fit_ids=len(fit_ids), n_val_imgs=int(val_mask.sum()),
  n_val_ids=len(val_ids), fit_val_intersection=len(fit_ids & val_ids), arm=args.arm, seed=args.seed)

model, info = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'),
                          os.path.join(C.SHM, 'weights', 'MSMT17_clipreid_ViT-B-16_60.pth'), num_classes=len(fit_ids))
L(event='load', **{k: v for k, v in info.items() if k != 'missing'}, missing=info['missing'])
model = model.to(dev)
head = [p for n, p in model.named_parameters() if n.startswith(('classifier', 'bottleneck')) and p.requires_grad]
back = [p for n, p in model.named_parameters() if not n.startswith(('classifier', 'bottleneck')) and p.requires_grad]
opt = torch.optim.Adam([{'params': back, 'lr': args.lr}, {'params': head, 'lr': args.lr * args.head_lr_mult}],
                       weight_decay=1e-4)
base_lrs = [g['lr'] for g in opt.param_groups]

# PK sampler (own RNG stream)
by_id = {}
for i, l in enumerate(tr_lab):
    by_id.setdefault(l, []).append(i)
rs_sampler = np.random.RandomState(args.seed)

def epoch_batches():
    """Standard RandomIdentitySampler: every image of every ID is used once per epoch in K-chunks."""
    chunks = {}
    for l, pool in by_id.items():
        pool = list(pool)
        if len(pool) < args.K:
            pool = list(rs_sampler.choice(pool, args.K, replace=True))
        rs_sampler.shuffle(pool)
        chunks[l] = [pool[i:i + args.K] for i in range(0, len(pool) - args.K + 1, args.K)]
    avail = [l for l in chunks if chunks[l]]
    batches = []
    while len(avail) >= args.P:
        sel = rs_sampler.choice(avail, args.P, replace=False)
        b = []
        for l in sel:
            b += chunks[l].pop(0)
        batches.append(b)
        avail = [l for l in avail if chunks[l]]
    return batches

steps_per_epoch = sum(max(len(v), args.K) // args.K for v in by_id.values()) // args.P  # approx; LR schedule only
total_steps = steps_per_epoch * args.epochs
warm = steps_per_epoch  # 1 epoch linear warmup then cosine

def set_lr(step):
    f = (step + 1) / warm if step < warm else 0.5 * (1 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
    for g, b in zip(opt.param_groups, base_lrs):
        g['lr'] = b * max(f, 0.01)

g_std = torch.Generator(device=dev); g_std.manual_seed(args.seed * 1000 + 1)
g_night = torch.Generator(device=dev); g_night.manual_seed(args.seed * 1000 + 2)
NIGHT = ['dim', 'dim_strong', 'gray', 'chan', 'dim_gray', 'dim_chan']  # B: one of these, uniformly, on half the batch

def night_aug(x):
    """x float (B,3,128,64) in [0,1]. Draws are made in both arms (identical RNG use); applied only in B."""
    B = x.shape[0]
    apply = torch.rand(B, generator=g_night, device=dev) < 0.5
    kind = torch.randint(0, len(NIGHT), (B,), generator=g_night, device=dev)
    ch = torch.randint(0, 3, (B,), generator=g_night, device=dev)
    xd = C.dim(x, C.DIM, g_night); xs = C.dim(x, C.DIM_STRONG, g_night)
    if args.arm == 'A':
        return x, 0
    cand = torch.stack([xd, xs, C.gray(x), C.channel(x, ch), C.gray(xd), C.channel(xd, ch)])  # (6,B,3,H,W)
    out = cand[kind, torch.arange(B, device=dev)]
    out = torch.where(apply.view(-1, 1, 1, 1), out, x)
    return out, int(apply.sum())

def std_aug(x):
    """flip 0.5, pad 10 + random crop, random erasing 0.5 (on model-size, normalised tensor)."""
    B, _, H, W = x.shape
    flip = torch.rand(B, generator=g_std, device=dev) < 0.5
    x = torch.where(flip.view(-1, 1, 1, 1), x.flip(3), x)
    xp = F.pad(x, (10, 10, 10, 10))
    oy = torch.randint(0, 21, (B,), generator=g_std, device=dev); ox = torch.randint(0, 21, (B,), generator=g_std, device=dev)
    yy = (torch.arange(H, device=dev)[None] + oy[:, None]); xx = (torch.arange(W, device=dev)[None] + ox[:, None])
    x = xp[torch.arange(B, device=dev)[:, None, None, None], torch.arange(3, device=dev)[None, :, None, None],
           yy[:, None, :, None], xx[:, None, None, :]]
    er = torch.rand(B, generator=g_std, device=dev) < 0.5
    area = (torch.rand(B, generator=g_std, device=dev) * 0.38 + 0.02) * H * W
    ar = torch.exp(torch.rand(B, generator=g_std, device=dev) * (math.log(3.33) - math.log(0.3)) + math.log(0.3))
    eh = (area * ar).sqrt().clamp(1, H - 1).long(); ew = (area / ar).sqrt().clamp(1, W - 1).long()
    ey = (torch.rand(B, generator=g_std, device=dev) * (H - eh)).long(); ex = (torch.rand(B, generator=g_std, device=dev) * (W - ew)).long()
    Y = torch.arange(H, device=dev)[None, :, None]; X = torch.arange(W, device=dev)[None, None, :]
    m = (Y >= ey[:, None, None]) & (Y < (ey + eh)[:, None, None]) & (X >= ex[:, None, None]) & (X < (ex + ew)[:, None, None]) & er[:, None, None]
    noise = torch.rand(x.shape, generator=g_std, device=dev) * 2 - 1
    return torch.where(m[:, None], noise, x)

def triplet_hard(f, y, margin=0.3):
    dist = torch.cdist(f.float(), f.float())
    same = y[:, None] == y[None]
    ap_ = (dist * same).max(1).values
    an = dist.masked_fill(same, float('inf')).min(1).values
    return F.relu(ap_ - an + margin).mean()

def ce_ls(logits, y, eps=0.1):
    lp = F.log_softmax(logits.float(), 1)
    return (-(1 - eps) * lp.gather(1, y[:, None]).squeeze(1) - eps * lp.mean(1)).mean()

@torch.no_grad()
def val_eval():
    """Held-out TRAIN identities: one image per (id, cam) as query, rest gallery, standard same-cam drop."""
    model.eval()
    feats = []
    for s in range(0, len(va_imgs), 256):
        u8 = torch.from_numpy(va_imgs[s:s + 256]).to(dev)
        x, _ = C.make_view(u8, 'clean', 128, None)
        with torch.autocast('cuda', dtype=torch.bfloat16):
            feats.append(F.normalize(model(x).float(), dim=1))
    f = torch.cat(feats)
    seen, qi = set(), []
    for i, (p, c) in enumerate(zip(va_pids, va_cams)):
        if (p, c) not in seen:
            seen.add((p, c)); qi.append(i)
    qi = np.array(qi); gi = np.setdiff1d(np.arange(len(va_pids)), qi)
    sim = (f[qi] @ f[gi].T).cpu().numpy()
    aps, r1 = [], []
    for r, q in enumerate(qi):
        valid = ~((va_pids[gi] == va_pids[q]) & (va_cams[gi] == va_cams[q]))
        s_, m_ = sim[r][valid], (va_pids[gi] == va_pids[q])[valid]
        if m_.sum() == 0:
            continue
        o = np.argsort(-s_); m_ = m_[o]
        cum = np.cumsum(m_); aps.append(((cum / np.arange(1, len(m_) + 1)) * m_).sum() / m_.sum()); r1.append(m_[0])
    model.train()
    return float(np.mean(aps) * 100), float(np.mean(r1) * 100), len(aps)

vm, vr, vn = val_eval()
L(event='val', epoch=0, val_mAP=vm, val_rank1=vr, n_val_queries=vn)
model.train()
step = 0
fixed_batch = None
p_before = back[-1].detach().clone()
for ep in range(1, args.epochs + 1):
    te = time.time(); tot = {'id': 0., 'tri': 0., 'n_night': 0}; nb = 0
    torch.cuda.reset_peak_memory_stats()
    for b in epoch_batches():
        if args.overfit_one_batch:
            fixed_batch = fixed_batch or b; b = fixed_batch
        set_lr(step)
        idx = torch.tensor(b, device=dev)
        y = torch.from_numpy(tr_lab[b]).to(dev)
        x = tr_imgs[idx].permute(0, 3, 1, 2).float() / 255
        x, n_night = night_aug(x)
        x = std_aug(C.to_model(x))
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f, fp, s1, s2 = model(x)
        l_id = ce_ls(s1, y) + ce_ls(s2, y)
        l_tri = triplet_hard(f, y) + triplet_hard(fp, y)
        loss = 0.25 * l_id + 1.0 * l_tri
        assert torch.isfinite(loss), f'non-finite loss at step {step}'
        if step == 0:
            L(event='step0', ce_head1=float(ce_ls(s1, y)), log_num_classes=math.log(len(fit_ids)), loss=float(loss))
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step == 0:
            L(event='param_change_after_step1', max_abs_delta=float((back[-1].detach() - p_before).abs().max()))
        tot['id'] += float(l_id); tot['tri'] += float(l_tri); tot['n_night'] += n_night; nb += 1; step += 1
        if args.max_steps and step >= args.max_steps:
            break
        if args.overfit_one_batch and step % 10 == 0:
            L(event='overfit', step=step, l_id=float(l_id), l_tri=float(l_tri))
    rec = dict(event='epoch', epoch=ep, steps=step, l_id=tot['id'] / nb, l_tri=tot['tri'] / nb,
               night_frac=tot['n_night'] / (nb * args.P * args.K), epoch_secs=round(time.time() - te, 1),
               peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9, lr_back=opt.param_groups[0]['lr'])
    if not args.max_steps and not args.overfit_one_batch:
        rec['val_mAP'], rec['val_rank1'], _ = val_eval()
    L(**rec)
    if args.max_steps or args.overfit_one_batch:
        break

sd = {k: v for k, v in model.state_dict().items() if not k.startswith('classifier')}
ck = os.path.join(args.out, 'final.pth')
torch.save(sd, ck)
L(event='saved', path=ck, sha256=C.sha256(ck), epochs_completed=ep, planned_epochs=args.epochs)
# save -> reload -> eval round trip on the validation IDs
vm1, vr1, _ = val_eval()
model, _ = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'), ck)
model = model.to(dev)
vm2, vr2, _ = val_eval()
L(event='roundtrip', val_mAP_in_memory=vm1, val_mAP_reloaded=vm2, abs_diff=abs(vm1 - vm2))
assert abs(vm1 - vm2) < 0.05, 'save/reload changed the model'
