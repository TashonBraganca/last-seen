"""P5: LR tables, split-conformal thresholds, p_recognise, from the selected model's score files (frozen evaluator output).
Fit on half 1 of query IDs, report on half 2 (p5_id_halves.json, written before fitting)."""
import json, os, sys
import numpy as np

S = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'reid')
R = os.path.join(S, 'results')
model = sys.argv[1]
OUT = os.path.join(S, sys.argv[2] if len(sys.argv) > 2 else "contracts"); os.makedirs(OUT, exist_ok=True)
REGIME = {'day': 'clean', 'dusk': 'dim', 'night_colour': 'dim_strong', 'infrared': 'dim_nir'}
H = [24, 32, 48, 64, 96, 128]
BINS_PX = [0, 32, 48, 64, 96, 128, 10000]
EDGES = np.round(np.arange(0.60, 1.0001, 0.002), 4)  # scores of fine-tuned models sit in [0.95, 1.0]; 0.025 bins collapsed them
CLIP, IR_CAP, ALPHA = (0.05, 20.0), (1 / 3, 3.0), 0.1

halves = json.load(open(os.path.join(R, 'p5_id_halves.json')))
h1, h2 = set(halves['half1_fit']), set(halves['half2_report'])
assert not (h1 & h2)
metrics = json.load(open(os.path.join(R, model, 'metrics.json')))


def dens(x):
    c, _ = np.histogram(np.clip(x, EDGES[0], EDGES[-1] - 1e-6), EDGES)
    c = c.astype(float) + 0.5
    k = np.exp(-0.5 * (np.arange(-3, 4) / 1.0) ** 2); k /= k.sum()
    c = np.convolve(np.pad(c, 3, mode='edge'), k, mode='valid')
    return c / c.sum()


def boot(v, pid, reps=2000, seed=0):
    u, inv = np.unique(pid, return_inverse=True)
    s = np.bincount(inv, weights=v); cnt = np.bincount(inv).astype(float)
    w = np.random.RandomState(seed).multinomial(len(u), np.ones(len(u)) / len(u), size=reps)
    b = (w @ s) / (w @ cnt)
    return [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))]


lr_tab, rel, conf_thr, conf_size, conf_cov, conf_detail = {}, {}, {}, {}, {}, {}
prec, n_tab, ci_tab = {}, {}, {}
for reg, cond in REGIME.items():
    lr_tab[reg], rel[reg], conf_detail[reg] = {}, {}, {}
    prec[reg], ci_tab[reg] = [], []
    for bi, h in enumerate(H):
        z = np.load(os.path.join(S, 'scores', model, f'{cond}_{h}.npz'))
        qp = z['q_pid']
        in1 = np.isin(qp, list(h1)); in2 = ~in1
        gq = z['gen_q']; gs = z['gen_s'].astype(float)
        imp = z['imp_s'].astype(float)
        g1, g2 = gs[in1[gq]], gs[in2[gq]]
        i1, i2 = imp[in1].ravel(), imp[in2].ravel()
        lr = np.clip(dens(g1) / dens(i1), *CLIP)
        if reg == 'infrared':
            lr = np.clip(lr, *IR_CAP)
        key = str(BINS_PX[bi])  # lower edge, matches the search lane's placeholder schema
        lr_tab[reg][key] = [round(float(v), 4) for v in lr]
        # reliability on half 2: empirical density ratio vs predicted LR, in predicted-LR bins
        idx_g = np.clip(np.digitize(g2, EDGES) - 1, 0, len(lr) - 1); idx_i = np.clip(np.digitize(i2, EDGES) - 1, 0, len(lr) - 1)
        rows = []
        for lo, hi in [(0, 0.2), (0.2, 0.5), (0.5, 2), (2, 5), (5, 1e9)]:
            sel = (lr >= lo) & (lr < hi)
            pg = np.isin(idx_g, np.flatnonzero(sel)).mean(); pi = np.isin(idx_i, np.flatnonzero(sel)).mean()
            pred = float(np.exp(np.mean(np.log(lr[sel])))) if sel.any() else None
            emp = float(pg / pi) if pi > 0 else None
            rows.append(dict(lr_range=[lo, hi], pred_lr_geomean=pred, empirical_lr_half2=emp,
                             frac_genuine=float(pg), frac_impostor=float(pi)))
        rel[reg][key] = rows
        # conformal: per query best genuine score (true match in list iff best genuine >= threshold)
        best = np.full(len(qp), -np.inf)
        np.maximum.at(best, gq, gs)
        b1 = np.sort(best[in1]); n1 = len(b1)
        k = int(np.floor(ALPHA * (n1 + 1)))
        thr = float(b1[k - 1]) if k >= 1 else float(b1[0] - 1e-6)
        cov2 = float((best[in2] >= thr).mean())
        top = z['top_s'].astype(float); nval = z['nvalid']
        exact = top[:, -1] < thr
        size_exact = (top >= thr).sum(1)
        ngen = np.bincount(gq, minlength=len(qp))
        g_above = np.bincount(gq, weights=(gs >= thr), minlength=len(qp))
        size_est = g_above + (nval - ngen) * (imp >= thr).mean(1)
        size = np.where(exact, size_exact, size_est)[in2]
        conf_detail[reg][str(h)] = dict(threshold=thr, coverage_half2=cov2, mean_list_size_half2=float(size.mean()),
                                        median_list_size_half2=float(np.median(size)), share_estimated=float((~exact[in2]).mean()),
                                        n_fit_queries=int(n1), n_report_queries=int(in2.sum()), gallery=int(nval.mean()))
        # p_recognise: rank-1 per cell (all queries), proxy
        pq = np.load(os.path.join(R, model, 'perquery', f'{cond}_{h}.npz'))
        r1 = pq['rank1_hit'].astype(float)
        prec[reg].append(round(float(r1.mean()), 4)); ci_tab[reg].append([round(v, 4) for v in boot(r1, pq['q_pid'])])
    conf_thr[reg] = conf_detail[reg]['64']['threshold']
    conf_size[reg] = conf_detail[reg]['64']['mean_list_size_half2']
    conf_cov[reg] = conf_detail[reg]['64']['coverage_half2']
    n_tab[reg] = [int(metrics['n_query'])] * len(H)

src = (f'Measured: CLIP-ReID ViT-B/16 ({model}), Market-1501 test, query clean, gallery under proxy conditions. '
       f'Regime map: day=clean, dusk=dim (gamma 2.0 gain 0.45 + noise + blur), night_colour=dim_strong (gain 0.20), '
       f'infrared=dim_nir PROXY (dim then red channel replicated; NOT real infrared). Height bins measured at their lower edge '
       f'(24 px for <32). Fit half of query IDs, report the other half (p5_id_halves.json). LLVIP thermal same-instant matching is '
       f'reported separately as an optimistic upper bound and is not used here; the LLVIP different-moment test failed (bad tracks).')
lr_json = dict(placeholder=False, source=src, score='cosine similarity of L2-normalised CLIP-ReID features',
               score_bins=[float(e) for e in EDGES], lr=lr_tab, clip=[CLIP[0], CLIP[1]], infrared_cap=[round(IR_CAP[0], 3), IR_CAP[1]],
               reliability_half2=rel, model=model, eval_sha256=metrics['eval_sha256'])
conf_json = dict(placeholder=False, source=src, alpha=ALPHA, threshold=conf_thr, mean_list_size=conf_size, coverage_half2=conf_cov,
                 reference_height_px=64, by_height=conf_detail,
                 note=f'List size counts gallery images scoring >= threshold out of ~{conf_detail["day"]["64"]["gallery"]} gallery images '
                      f'(Market test gallery). Sizes above 500 are estimated from 200 random impostors per query. '
                      f'A conformal list is not a likelihood ratio.')
pod_json = dict(placeholder=False, source=src + ' p_recognise = rank-1 at the cell, a PROXY for a reviewer recognising the child.',
                height_bins_px=BINS_PX, regimes=list(REGIME), p_recognise=prec, n=n_tab, ci95=ci_tab,
                n_ids=750, ci_method='bootstrap over query identities, 2000 reps', model=model, eval_sha256=metrics['eval_sha256'])
for fn, obj in [('lr_table.json', lr_json), ('conformal.json', conf_json), ('pod_table.reid.json', pod_json)]:
    json.dump(obj, open(os.path.join(OUT, fn), 'w'), indent=1)
print('p_recognise', json.dumps(prec))
print('conformal @64px', {r: (round(conf_thr[r], 3), round(conf_size[r], 1), round(conf_cov[r], 3)) for r in REGIME})
for r in REGIME:
    print(r, {h: (round(v['mean_list_size_half2'], 1), round(v['coverage_half2'], 3)) for h, v in conf_detail[r].items()})
