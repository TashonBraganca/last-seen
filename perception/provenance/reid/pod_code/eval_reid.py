"""Frozen evaluator: Market-1501 query (clean, native) vs gallery under each (condition, height) cell.
Standard protocol: drop junk (pid -1) from gallery, keep distractors (pid 0) as negatives,
drop gallery images with the same pid AND same camera as the query.
Writes metrics JSON + per-query AP/rank-1 files (/workspace) and score arrays for P5 (/dev/shm)."""
import argparse, json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument('--ckpt', required=True)
ap.add_argument('--name', required=True)
ap.add_argument('--conds', default=','.join(C.CONDITIONS))
ap.add_argument('--heights', default=','.join(map(str, C.HEIGHTS)))
ap.add_argument('--res', default=os.path.join(C.SHM, 'results'))
ap.add_argument('--scores', default=os.path.join(C.SHM, 'scores'))
ap.add_argument('--save_scores', type=int, default=1)
ap.add_argument('--bs', type=int, default=256)
args = ap.parse_args()

BS_FIXED = 256  # noise seeding depends on batch layout; keep constant across models
assert args.bs == BS_FIXED
C.gpu_setup()
dev = 'cuda'
t0 = time.time()
self_sha = C.sha256(os.path.abspath(__file__))
common_sha = C.sha256(C.__file__)
print('eval_reid sha256', self_sha, 'common sha256', common_sha, flush=True)

d = np.load(os.path.join(C.SHM, 'data', 'test.npz'))
q_imgs, q_pids, q_cams = d['q_imgs'], d['q_pids'], d['q_cams']
g_keep = d['g_pids'] != -1
g_imgs, g_pids, g_cams = d['g_imgs'][g_keep], d['g_pids'][g_keep], d['g_cams'][g_keep]
print(f'query {q_imgs.shape} ids={len(set(q_pids))}; gallery after junk drop {g_imgs.shape} '
      f'(dropped {int((~g_keep).sum())} junk), ids incl distractor={len(set(g_pids))}, distractors={int((g_pids==0).sum())}', flush=True)

model, load_info = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'), args.ckpt)
model = model.to(dev).eval()


@torch.no_grad()
def extract(imgs, cond, h, seed_base):
    feats, lum = [], []
    gen = torch.Generator(device=dev)
    for bi, s in enumerate(range(0, len(imgs), BS_FIXED)):
        gen.manual_seed(seed_base + bi * 100003)
        u8 = torch.from_numpy(imgs[s:s + BS_FIXED]).to(dev)
        x, pre = C.make_view(u8, cond, h, gen)
        lum.append(C.gray(pre)[:, 0].mean(dim=(1, 2)).float().cpu())
        with torch.autocast('cuda', dtype=torch.bfloat16):
            f = model(x)
        feats.append(torch.nn.functional.normalize(f.float(), dim=1))
    return torch.cat(feats), torch.cat(lum)


qf, qlum = extract(q_imgs, 'clean', 128, 7)
qp = torch.from_numpy(q_pids).to(dev); qc = torch.from_numpy(q_cams).to(dev)
gp = torch.from_numpy(g_pids).to(dev); gc = torch.from_numpy(g_cams).to(dev)
nq = len(q_pids)
conds = args.conds.split(','); heights = [int(h) for h in args.heights.split(',')]
os.makedirs(os.path.join(args.res, args.name, 'perquery'), exist_ok=True)
if args.save_scores:
    os.makedirs(os.path.join(args.scores, args.name), exist_ok=True)
metrics = dict(name=args.name, ckpt=args.ckpt, load_info={k: v for k, v in load_info.items() if k != 'missing'},
               eval_sha256=self_sha, common_sha256=common_sha, n_query=nq, n_gallery=int(len(g_pids)),
               protocol='market1501 standard: junk -1 dropped, distractor 0 kept, same pid+cam dropped; query clean native 128px',
               cells={})
mem0 = torch.cuda.max_memory_allocated()
for ci, cond in enumerate(conds):
    for h in heights:
        tc = time.time()
        gf, glum = extract(g_imgs, cond, h, 1000003 * (C.CONDITIONS.index(cond) + 1) + h)
        APs = np.zeros(nq, np.float32); hit1 = np.zeros(nq, bool); nvalid = np.zeros(nq, np.int32)
        top_s, top_g, gen_s, gen_q, imp_s = [], [], [], [], []
        rng = np.random.RandomState(12345)
        for s in range(0, nq, 256):
            e = min(nq, s + 256)
            sim = qf[s:e] @ gf.T
            invalid = (gp[None] == qp[s:e, None]) & (gc[None] == qc[s:e, None])
            pos = (gp[None] == qp[s:e, None]) & ~invalid
            sim_m = sim.masked_fill(invalid, float('-inf'))
            order = torch.argsort(sim_m, dim=1, descending=True)
            m = torch.gather(pos, 1, order).float()
            npos = m.sum(1)
            assert (npos > 0).all(), 'query without a valid gallery match'
            cum = m.cumsum(1)
            ranks = torch.arange(1, m.shape[1] + 1, device=dev).float()
            APs[s:e] = ((cum / ranks) * m).sum(1).div(npos).cpu().numpy()
            hit1[s:e] = (m[:, 0] > 0).cpu().numpy()
            nvalid[s:e] = (~invalid).sum(1).cpu().numpy()
            if args.save_scores:
                ss = torch.gather(sim_m, 1, order[:, :500])
                top_s.append(ss.half().cpu().numpy()); top_g.append(m[:, :500].bool().cpu().numpy())
                pi = pos.nonzero()
                gen_s.append(sim[pi[:, 0], pi[:, 1]].half().cpu().numpy()); gen_q.append((pi[:, 0] + s).int().cpu().numpy())
                neg = (~pos & ~invalid).cpu().numpy()
                simc = sim.float().cpu().numpy()
                for r in range(e - s):
                    idx = np.flatnonzero(neg[r]); pick = rng.choice(idx, 200, replace=False)
                    imp_s.append(simc[r, pick].astype(np.float16))
        cell = f'{cond}_{h}'
        res = dict(cond=cond, height=h, rank1=float(hit1.mean() * 100), mAP=float(APs.mean() * 100),
                   n_query=nq, mean_valid_gallery=float(nvalid.mean()), gallery_mean_luma=float(glum.mean()),
                   query_mean_luma=float(qlum.mean()), secs=round(time.time() - tc, 1))
        metrics['cells'][cell] = res
        np.savez(os.path.join(args.res, args.name, 'perquery', cell + '.npz'),
                 q_index=np.arange(nq), q_pid=q_pids, AP=APs, rank1_hit=hit1)
        if args.save_scores:
            np.savez(os.path.join(args.scores, args.name, cell + '.npz'), top_s=np.concatenate(top_s), top_genuine=np.concatenate(top_g),
                     gen_s=np.concatenate(gen_s), gen_q=np.concatenate(gen_q), imp_s=np.stack(imp_s), q_pid=q_pids, nvalid=nvalid)
        print(f"[{cell}] rank1={res['rank1']:.2f} mAP={res['mAP']:.2f} luma={res['gallery_mean_luma']:.3f} ({res['secs']}s)", flush=True)
        json.dump(metrics, open(os.path.join(args.res, args.name, 'metrics.json'), 'w'), indent=1)

metrics['peak_gpu_mem_gb'] = torch.cuda.max_memory_allocated() / 1e9
metrics['wall_secs'] = round(time.time() - t0, 1)
json.dump(metrics, open(os.path.join(args.res, args.name, 'metrics.json'), 'w'), indent=1)
print('peak GPU GB', metrics['peak_gpu_mem_gb'], 'wall', metrics['wall_secs'], flush=True)
