"""P5 model selection on Market-TRAIN validation IDs (never test). Score = mean mAP over 7 conditions x heights {32,64,128}.
Query = first image per (id, camera); rest gallery; same id + same camera dropped."""
import json, os, sys
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

C.gpu_setup(); dev = 'cuda'
names = sys.argv[1].split(',')     # name=ckpt pairs
split = json.load(open(os.path.join(C.SHM, 'results', 'train_val_split.json')))
d = np.load(os.path.join(C.SHM, 'data', 'train.npz'))
m = np.isin(d['pids'], split['val_ids'])
imgs, pids, cams = d['imgs'][m], d['pids'][m], d['cams'][m]
seen, qi = set(), []
for i, (p, c) in enumerate(zip(pids, cams)):
    if (p, c) not in seen:
        seen.add((p, c)); qi.append(i)
qi = np.array(qi); gi = np.setdiff1d(np.arange(len(pids)), qi)
print('val imgs', len(pids), 'ids', len(set(pids)), 'queries', len(qi), 'gallery', len(gi), flush=True)
HS = [32, 64, 128]
out = {'split_file': 'train_val_split.json', 'n_val_ids': int(len(set(pids))), 'n_query': int(len(qi)), 'n_gallery': int(len(gi)),
       'criterion': 'mean mAP over 7 conditions x heights 32,64,128', 'common_sha256': C.sha256(C.__file__), 'models': {}}
for nm in names:
    name, ck = nm.split('=')
    net, info = C.load_reid(os.path.join(C.SHM, 'weights', 'ViT-B-16.pt'), ck)
    net = net.to(dev).eval()

    @torch.no_grad()
    def feats(u8, cond, h, seed):
        gen = torch.Generator(device=dev); fs = []
        for bi, s in enumerate(range(0, len(u8), 256)):
            gen.manual_seed(seed + bi * 100003)
            x, _ = C.make_view(torch.from_numpy(u8[s:s + 256]).to(dev), cond, h, gen)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                fs.append(F.normalize(net(x).float(), dim=1))
        return torch.cat(fs)

    qf = feats(imgs[qi], 'clean', 128, 7)
    cells = {}
    for cond in C.CONDITIONS:
        for h in HS:
            gf = feats(imgs[gi], cond, h, 555 + 1000003 * (C.CONDITIONS.index(cond) + 1) + h)
            sim = (qf @ gf.T).cpu().numpy()
            aps = []
            for r, q in enumerate(qi):
                valid = ~((pids[gi] == pids[q]) & (cams[gi] == cams[q]))
                s_, mm = sim[r][valid], (pids[gi] == pids[q])[valid]
                if mm.sum() == 0:
                    continue
                o = np.argsort(-s_); mm = mm[o]; cum = np.cumsum(mm)
                aps.append(((cum / np.arange(1, len(mm) + 1)) * mm).sum() / mm.sum())
            cells[f'{cond}_{h}'] = float(np.mean(aps) * 100)
    score = float(np.mean(list(cells.values())))
    out['models'][name] = dict(ckpt=ck, ckpt_sha256=info['ckpt_sha256'], val_score=score, cells=cells)
    print(name, 'VAL SCORE', round(score, 2), {k: round(v, 1) for k, v in cells.items() if k.endswith('_64')}, flush=True)
cands = [n for n in out['models'] if n != 'base']
out['selected'] = max(cands, key=lambda n: out['models'][n]['val_score'])
print('SELECTED', out['selected'])
json.dump(out, open(os.path.join(C.SHM, 'results', 'val_select.json'), 'w'), indent=1)
