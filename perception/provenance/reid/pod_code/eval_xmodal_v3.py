"""v3 (v2 + safe checkpoint load, PLAN Revision 5). Cross-modality tests (frozen before results; hash recorded in PLAN revision).
Tests:
  llvip_same : query visible crop at frame t, positive = thermal crop of the SAME box at t (optimistic upper bound).
  llvip_t1   : query visible at t, positive = thermal crop of the IoU-linked box at the next frame (t+1, pose/position changed).
  For both, the gallery per query = positive + thermal crops of other people in the positive's frame + all usable thermal
  crops from OTHER scenes (certain impostors). Same-scene other-frame crops are excluded (could be the same person).
  market_<cond>_<h>: Market query/gallery with the standard protocol (same code as eval_reid.py), for non-CLIP models.
Models: clipreid:<ckpt path>  |  agw:<ckpt path>
Thermal (LWIR) is not NIR CCTV."""
import argparse, json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--model', required=True)
ap.add_argument('--name', required=True)
ap.add_argument('--tests', default='llvip_same,llvip_t1')
ap.add_argument('--market_cells', default='')
args = ap.parse_args()
C.gpu_setup(); dev = 'cuda'
self_sha = C.sha256(os.path.abspath(__file__))
print('eval_xmodal sha256', self_sha, 'common', C.sha256(C.__file__), flush=True)

kind, path = args.model.split(':', 1)
if kind == 'clipreid':
    net, info = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'), path)
    net = net.to(dev).eval()

    def embed(x01, modal):            # x01 float (B,3,H,W) in [0,1]; modal ignored
        with torch.autocast('cuda', dtype=torch.bfloat16):
            return F.normalize(net(C.to_model(x01)).float(), dim=1)
else:
    import importlib.util  # v2: AGW model.py collides with CLIP-ReID's 'model' package; load it by file path
    sys.path.insert(0, os.path.join(C.SHM, 'agw'))
    _spec = importlib.util.spec_from_file_location('agw_model', os.path.join(C.SHM, 'agw', 'model.py'))
    _agw = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_agw)
    embed_net = _agw.embed_net
    net = embed_net(395, no_local='on', gm_pool='on', arch='resnet50')
    import numpy as _np  # v3: weights_only load with an explicit numpy allowlist (no arbitrary unpickling)
    from numpy._core.multiarray import _reconstruct, scalar
    _G = [(_reconstruct, 'numpy.core.multiarray._reconstruct'), (scalar, 'numpy.core.multiarray.scalar'), _np.ndarray,
          (_np.dtype, 'numpy.dtype')] + [type(_np.dtype(t)) for t in (_np.float64, _np.float32, _np.int64)]
    with torch.serialization.safe_globals(_G):
        ck = torch.load(path, map_location='cpu', weights_only=True)
    print('[agw ckpt stored metrics] epoch', ck.get('epoch'), 'SYSU rank1', float(ck['cmc'][0]), 'mAP', float(ck['mAP']), flush=True)
    sd = ck['net'] if 'net' in ck else ck
    own = net.state_dict()
    matched = [k for k in sd if k in own and own[k].shape == sd[k].shape]
    missing = [k for k in own if k not in sd]
    unexpected = [k for k in sd if k not in own]
    print('[agw load] matched', len(matched), 'missing', len(missing), missing[:5], 'unexpected', len(unexpected), unexpected[:5], flush=True)
    assert len(missing) == 0, 'AGW keys missing'
    net.load_state_dict(sd)
    info = dict(ckpt=path, ckpt_sha256=C.sha256(path), n_matched=len(matched), n_missing=len(missing), n_unexpected=len(unexpected),
                ckpt_epoch=int(ck.get('epoch', -1)) if isinstance(ck, dict) else -1)
    net = net.to(dev).eval()
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)

    def embed(x01, modal):            # modal 1 visible stem, 2 thermal stem
        x = F.interpolate(x01, size=(288, 144), mode='bilinear', align_corners=False)
        x = (x - mean) / std
        with torch.no_grad():
            _, feat = net(x, x, modal)
        return F.normalize(feat.float(), dim=1)


@torch.no_grad()
def feats(u8, modal, cond='clean', h=128, seed_base=0):
    out = []
    gen = torch.Generator(device=dev)
    for bi, s in enumerate(range(0, len(u8), 256)):
        gen.manual_seed(seed_base + bi * 100003)
        x = torch.from_numpy(u8[s:s + 256]).to(dev).permute(0, 3, 1, 2).float() / 255
        if x.shape[2] == 128:     # Market crops: same view pipeline as eval_reid (height, then condition)
            x = C.apply_condition(C.to_height(x, h), cond, gen)
        out.append(embed(x, modal))
    return torch.cat(out)


def boot_ci(v, groups=None, reps=2000, seed=0):
    rs = np.random.RandomState(seed)
    if groups is None:
        idx = [rs.randint(0, len(v), len(v)) for _ in range(reps)]
        b = [v[i].mean() for i in idx]
    else:
        ug = np.unique(groups); gi = {g: np.flatnonzero(groups == g) for g in ug}
        b = []
        for _ in range(reps):
            pick = rs.choice(ug, len(ug), replace=True)
            b.append(np.concatenate([v[gi[g]] for g in pick]).mean())
    return [float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)]


res = dict(name=args.name, model=args.model, load_info=info, eval_xmodal_sha256=self_sha, common_sha256=C.sha256(C.__file__),
           note='LLVIP infrared is thermal LWIR, physically different from NIR CCTV; grayscale/NIR proxies and thermal bracket the real case.',
           tests={})
os.makedirs(os.path.join(C.SHM, 'results', args.name), exist_ok=True)

if any(t.startswith('llvip') for t in args.tests.split(',')):
    T = np.load(os.path.join(C.SHM, 'llvip', 'llvip_test_tracks.npz'))
    scene, f0 = T['scene'], T['f0']
    qv = feats(T['vis0'], 1)
    th0 = feats(T['th0'], 2)
    # frame id of the k=1 crop: next index in the same scene
    f1 = np.array([f[:2] + '%04d' % (int(f[2:]) + 1) for f in f0])
    th1_all = feats(T['th1'], 2)
    for test in args.tests.split(','):
        if test == 'llvip_same':
            qi = np.arange(len(f0)); pos_feat, pos_frame = th0, f0
        elif test == 'llvip_t1':
            qi = np.flatnonzero(T['have1']); pos_feat, pos_frame = th1_all, f1
        else:
            continue
        ranks = []
        for i in qi:
            # impostors: other people in the positive's frame (thermal crops at t, usable boxes of that frame) + other scenes
            same_frame = np.flatnonzero((f0 == pos_frame[i]) & (np.arange(len(f0)) != i))
            other_scene = np.flatnonzero(scene != scene[i])
            imp = np.concatenate([same_frame, other_scene])
            if test == 'llvip_t1':
                imp = imp[imp != i]
            sp = float(qv[i] @ pos_feat[i])
            si = (th0[imp] @ qv[i]).cpu().numpy()
            ranks.append(1 + int((si >= sp).sum()))
        ranks = np.array(ranks)
        hit = (ranks == 1).astype(float); apv = 1.0 / ranks
        res['tests'][test] = dict(n_query=int(len(qi)), n_scenes=int(len(np.unique(scene[qi]))), rank1=float(hit.mean() * 100),
                                  mAP=float(apv.mean() * 100), rank1_ci95_query=boot_ci(hit), mAP_ci95_query=boot_ci(apv),
                                  rank1_ci95_scene_cluster=boot_ci(hit, scene[qi]), median_rank=float(np.median(ranks)),
                                  mean_gallery=None)
        np.savez(os.path.join(C.SHM, 'results', args.name, f'{test}_perquery.npz'), q_index=qi, rank=ranks, scene=scene[qi])
        print(test, json.dumps(res['tests'][test]), flush=True)

if args.market_cells:
    d = np.load(os.path.join(C.SHM, 'data', 'test.npz'))
    keep = d['g_pids'] != -1
    gpid, gcam = torch.from_numpy(d['g_pids'][keep]).to(dev), torch.from_numpy(d['g_cams'][keep]).to(dev)
    qpid, qcam = torch.from_numpy(d['q_pids']).to(dev), torch.from_numpy(d['q_cams']).to(dev)
    qf = feats(d['q_imgs'], 1, 'clean', 128, 7)
    for cell in args.market_cells.split(','):
        cond, h = cell.rsplit('_', 1); h = int(h)
        modal = 2 if cond in ('gray', 'nir_proxy', 'dim_gray', 'dim_nir') and kind == 'agw' else 1
        gf = feats(d['g_imgs'][keep], modal, cond, h, 1000003 * (C.CONDITIONS.index(cond) + 1) + h)
        APs, hits = [], []
        for s in range(0, len(qf), 256):
            sim = qf[s:s + 256] @ gf.T
            inv = (gpid[None] == qpid[s:s + 256, None]) & (gcam[None] == qcam[s:s + 256, None])
            pos = (gpid[None] == qpid[s:s + 256, None]) & ~inv
            order = torch.argsort(sim.masked_fill(inv, float('-inf')), 1, descending=True)
            m = torch.gather(pos, 1, order).float(); cum = m.cumsum(1)
            rk = torch.arange(1, m.shape[1] + 1, device=dev).float()
            APs.append(((cum / rk) * m).sum(1).div(m.sum(1)).cpu().numpy()); hits.append(m[:, 0].cpu().numpy())
        APs, hits = np.concatenate(APs), np.concatenate(hits)
        res['tests']['market_' + cell] = dict(n_query=int(len(APs)), rank1=float(hits.mean() * 100), mAP=float(APs.mean() * 100),
                                              modal=modal, rank1_ci95_query=boot_ci(hits), mAP_ci95_query=boot_ci(APs))
        print('market_' + cell, res['tests']['market_' + cell], flush=True)

json.dump(res, open(os.path.join(C.SHM, 'results', args.name, 'xmodal.json'), 'w'), indent=1)
print('done')
