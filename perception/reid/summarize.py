"""Build SUMMARY.md + summary.json from the pod result files (no GPU)."""
import json, os
import numpy as np

S = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'reid'); R = os.path.join(S, 'results')
COND = ['clean', 'dim', 'dim_strong', 'gray', 'nir_proxy', 'dim_gray', 'dim_nir']
H = [24, 32, 48, 64, 96, 128]
J = lambda *p: json.load(open(os.path.join(R, *p)))
ex = lambda *p: os.path.exists(os.path.join(R, *p))


def boot(v, pid, reps=2000, seed=0):
    u, inv = np.unique(pid, return_inverse=True)
    s = np.bincount(inv, weights=v); c = np.bincount(inv).astype(float)
    w = np.random.RandomState(seed).multinomial(len(u), np.ones(len(u)) / len(u), size=reps)
    b = (w @ s) / (w @ c)
    return [round(float(np.percentile(b, 2.5) * 100), 2), round(float(np.percentile(b, 97.5) * 100), 2)]


L, out = [], {}
base = J('base_msmt17_frozen', 'metrics.json')
L += ['# Re-ID results (P3, P4, P5)', '', f"eval_reid.py sha256 `{base['eval_sha256']}`, common.py sha256 `{base['common_sha256']}`", '',
      '## P3: CLIP-ReID MSMT17, zero-shot on Market-1501 (cross-domain)', '',
      f"Query: clean native crop (n={base['n_query']} queries, 750 IDs). Gallery: {base['n_gallery']} images under each condition. "
      "Cells: mAP / rank-1. gray, nir_proxy, dim_gray, dim_nir are PROXIES for infrared, not infrared.", '',
      '| condition | gallery luma | ' + ' | '.join(f'{h} px' for h in H) + ' |', '|---|---|' + '---|' * len(H)]
for c in COND:
    cells = [base['cells'][f'{c}_{h}'] for h in H]
    L.append(f"| {c} | {cells[-1]['gallery_mean_luma']:.3f} | " + ' | '.join(f"{x['mAP']:.1f} / {x['rank1']:.1f}" for x in cells) + ' |')
L.append(f"\nQuery mean luma {base['cells']['clean_128']['query_mean_luma']:.3f}. Peak GPU {base.get('peak_gpu_mem_gb', 0):.2f} GB, wall {base.get('wall_secs', 0)} s.")

ab = J('ab_compare.json'); out['ab'] = ab['primary']
L += ['', '## P4: night-augmented fine-tune, B minus A (2 seeds per arm, final epoch)', '',
      f"Primary cell {ab['primary']['cell']}: **B - A = {ab['primary']['dmap']:+.2f} mAP, 95% CI [{ab['primary']['ci95'][0]:.2f}, {ab['primary']['ci95'][1]:.2f}]**. "
      f"Clean 128 px: {ab['primary']['clean128_dmap']:+.2f}. Rule: {ab['primary']['rule']}. "
      f"**Kill rule fired: {ab['primary']['kill_rule_fired']}** (adopt B: {ab['primary']['adopt_B']}).",
      f"Alarms: max B - A {ab['alarms']['max_B_minus_A']:.1f} (over 15: {ab['alarms']['over_15']}); A/B identical anywhere: {ab['alarms']['A_B_identical_any_cell']}.",
      'CI: bootstrap over the 750 query identities, 2000 reps; per-query AP averaged over seeds within arm.', '',
      '| cell | base mAP | A mAP | B mAP | B - A | 95% CI | seed 1 | seed 2 | A rank-1 | B rank-1 |', '|---|---|---|---|---|---|---|---|---|---|']
for c in COND:
    for h in [32, 48, 64, 128]:
        v = ab['cells'][f'{c}_{h}']
        L.append(f"| {c}_{h} | {v['base_mAP']:.1f} | {v['A_mAP']:.1f} | {v['B_mAP']:.1f} | {v['dmap_B_minus_A']:+.2f} | "
                 f"[{v['dmap_ci95'][0]:.2f}, {v['dmap_ci95'][1]:.2f}] | {v['dmap_per_seed'][0]:+.2f} | {v['dmap_per_seed'][1]:+.2f} | {v['A_rank1']:.1f} | {v['B_rank1']:.1f} |")

# held-out corruptions (post-hoc)
if all(ex(f'ho_{r}', 'heldout.json') for r in ['base', 'A_s1', 'A_s2', 'B_s1', 'B_s2']):
    L += ['', '## Post-hoc: corruptions B never saw in training (PLAN Revision 3)', '',
          '| cell | base mAP | A mAP | B mAP | B - A | 95% CI |', '|---|---|---|---|---|---|']
    ho = {}
    cells = list(J('ho_base', 'heldout.json')['cells'])
    d4864 = []
    for cell in cells:
        ld = lambda r: np.load(os.path.join(R, f'ho_{r}', 'perquery_heldout', cell + '.npz'))
        b0 = ld('base'); pid = b0['q_pid']
        A = np.mean([ld(r)['AP'] for r in ['A_s1', 'A_s2']], 0); B = np.mean([ld(r)['AP'] for r in ['B_s1', 'B_s2']], 0)
        ci = boot(B - A, pid)
        ho[cell] = dict(base=float(b0['AP'].mean() * 100), A=float(A.mean() * 100), B=float(B.mean() * 100), d=float((B - A).mean() * 100), ci=ci)
        if cell.endswith('_48') or cell.endswith('_64'):
            d4864.append(B - A)
        L.append(f"| {cell} | {ho[cell]['base']:.1f} | {ho[cell]['A']:.1f} | {ho[cell]['B']:.1f} | {ho[cell]['d']:+.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] |")
    m = np.mean(d4864, 0); ci = boot(m, pid)
    verdict = 'B learned our synthetic transforms, not night' if (m.mean() * 100 < 3 or ci[0] <= 0) else 'B gain survives on unseen night corruptions'
    out['heldout'] = dict(cells=ho, mean_48_64=float(m.mean() * 100), ci95=ci, verdict=verdict)
    L.append(f"\nMean B - A over held-out cells at 48-64 px: **{m.mean() * 100:+.2f} mAP [{ci[0]:.2f}, {ci[1]:.2f}]**. Pre-set rule verdict: **{verdict}**.")

# validation selection
if ex('val_select.json'):
    vs = J('val_select.json'); out['val_select'] = {k: v['val_score'] for k, v in vs['models'].items()} | {'selected': vs['selected']}
    L += ['', '## P5 model selection on Market-TRAIN validation IDs (never test)', '',
          f"{vs['n_val_ids']} IDs, {vs['n_query']} queries, {vs['n_gallery']} gallery. Criterion: {vs['criterion']}.", '',
          '| model | val score | clean_64 | dim_64 | dim_gray_64 | dim_nir_64 |', '|---|---|---|---|---|---|']
    for k, v in vs['models'].items():
        c = v['cells']; L.append(f"| {k} | {v['val_score']:.2f} | {c['clean_64']:.1f} | {c['dim_64']:.1f} | {c['dim_gray_64']:.1f} | {c['dim_nir_64']:.1f} |")
    L.append(f"\nSelected: **{vs['selected']}**.")

# cross-modality
L += ['', '## Cross-modality (rank-1 %, 95% CI)', '',
      'LLVIP infrared is thermal (LWIR), physically different from NIR CCTV. LLVIP same-instant = query visible crop, gallery thermal crop of the same box at the '
      'same instant plus certain impostors (other people in that frame, all other sequences): an optimistic upper bound. '
      'The LLVIP different-moment test was dropped: IoU-linked pairs were often different people. Market proxy cells: standard protocol.', '',
      '| model | LLVIP same-instant (n) | LLVIP CI by query | CI by sequence | Market gray_64 | Market nir_proxy_64 | Market gray_128 | Market nir_proxy_128 |', '|---|---|---|---|---|---|---|---|']
xm = {}
for name, xr, mr in [('CLIP-ReID base', 'xm_base', 'base_msmt17_frozen'), ('CLIP-ReID A_s1', 'xm_A_s1', 'A_s1'), ('CLIP-ReID B_s1', 'xm_B_s1', 'B_s1'), ('AGW (SYSU-MM01)', 'xm_agw', None)]:
    if not ex(xr, 'xmodal.json'):
        continue
    x = J(xr, 'xmodal.json')['tests']; t = x.get('llvip_same')
    row = [name, f"{t['rank1']:.2f} ({t['n_query']})" if t else '-', str([round(v, 2) for v in t['rank1_ci95_query']]) if t else '-',
           str([round(v, 2) for v in t['rank1_ci95_scene_cluster']]) if t else '-']
    for cell in ['gray_64', 'nir_proxy_64', 'gray_128', 'nir_proxy_128']:
        if mr:
            z = np.load(os.path.join(R, mr, 'perquery', cell + '.npz')); r1 = z['rank1_hit'].astype(float)
            ci = boot(r1, z['q_pid']); row.append(f"{r1.mean() * 100:.1f} [{ci[0]:.1f}, {ci[1]:.1f}]")
        elif 'market_' + cell in x:
            v = x['market_' + cell]; row.append(f"{v['rank1']:.1f} [{v['rank1_ci95_query'][0]:.1f}, {v['rank1_ci95_query'][1]:.1f}]")
        else:
            row.append('-')
    xm[name] = row
    L.append('| ' + ' | '.join(row) + ' |')
out['xmodal'] = xm
if ex('xm_agw', 'xmodal.json'):
    a = J('xm_agw', 'xmodal.json')
    L.append(f"\nAGW load: {a['load_info']}. AGW Market cells: " + ', '.join(f"{k}: r1 {v['rank1']:.1f} mAP {v['mAP']:.1f}" for k, v in a['tests'].items() if k.startswith('market')))

# P5
if os.path.exists(os.path.join(S, 'contracts', 'conformal.json')):
    cf = json.load(open(os.path.join(S, 'contracts', 'conformal.json'))); pt = json.load(open(os.path.join(S, 'contracts', 'pod_table.reid.json')))
    L += ['', f"## P5: conformal lists (alpha 0.1) and p_recognise, model {pt['model']}", '',
          'Mean list size on held-out half of IDs (gallery ~15.9k), coverage in brackets.', '',
          '| regime | ' + ' | '.join(f'{h} px' for h in H) + ' |', '|---|' + '---|' * len(H)]
    for reg, byh in cf['by_height'].items():
        L.append(f'| {reg} | ' + ' | '.join(f"{byh[str(h)]['mean_list_size_half2']:.0f} ({byh[str(h)]['coverage_half2']:.2f})" for h in H) + ' |')
    L += ['', 'p_recognise (rank-1, PROXY for a reviewer recognising the child), 95% CI by identity:', '',
          '| regime | ' + ' | '.join(f'bin {a}-{b}' for a, b in zip(pt['height_bins_px'][:-1], pt['height_bins_px'][1:])) + ' |', '|---|' + '---|' * 6]
    for reg in pt['regimes']:
        L.append(f'| {reg} | ' + ' | '.join(f"{p:.3f} [{c[0]:.3f}, {c[1]:.3f}]" for p, c in zip(pt['p_recognise'][reg], pt['ci95'][reg])) + ' |')

# age
ag = ab.get('age_slice', {})
if ag:
    L += ['', '## Age slice (Market attribute labels; "teenager" here = university students, not children)', '',
          '| cell | age | n IDs | n queries | base rank-1 | chosen-arm rank-1 |', '|---|---|---|---|---|---|']
    for cell, row in ag.items():
        for a, r in row.items():
            if 'note' in r:
                L.append(f"| {cell} | {a} | {r['n_ids']} | {r['n_query']} | {r['base_rank1_point']} (point only) | too few IDs |")
            else:
                L.append(f"| {cell} | {a} | {r['n_ids']} | {r['n_query']} | {r['base_rank1']:.1f} {r['base_rank1_ci95']} | {r['chosen_rank1']:.1f} {r['chosen_rank1_ci95']} |")
open(os.path.join(R, 'SUMMARY.md'), 'w').write('\n'.join(L) + '\n')
json.dump(out, open(os.path.join(R, 'summary.json'), 'w'), indent=1)
print('\n'.join(L))
