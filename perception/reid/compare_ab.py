"""Paired A vs B comparison from the frozen evaluator's per-query files. Bootstrap over query identities."""
import json, os, sys
import numpy as np

S = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'reid')
R = os.path.join(S, 'results')
COND = ['clean', 'dim', 'dim_strong', 'gray', 'nir_proxy', 'dim_gray', 'dim_nir']
H = [24, 32, 48, 64, 96, 128]
A_RUNS, B_RUNS = ['A_s1', 'A_s2'], ['B_s1', 'B_s2']
REPS = 2000


def load(run, cell):
    z = np.load(os.path.join(R, run, 'perquery', cell + '.npz'))
    return z['AP'].astype(np.float64), z['rank1_hit'].astype(np.float64), z['q_pid']


def boot_delta(d, pid, reps=REPS, seed=0):
    """Mean of d with 95% CI, resampling identities (clusters) with replacement."""
    u, inv = np.unique(pid, return_inverse=True)
    s = np.bincount(inv, weights=d); c = np.bincount(inv).astype(float)
    rs = np.random.RandomState(seed)
    w = rs.multinomial(len(u), np.ones(len(u)) / len(u), size=reps)
    b = (w @ s) / (w @ c)
    return float(d.mean() * 100), [float(np.percentile(b, 2.5) * 100), float(np.percentile(b, 97.5) * 100)]


age = json.load(open(os.path.join(R, 'market_age.json')))['age_by_pid']
out = dict(eval_sha256={}, cells={}, primary=None)
for run in ['base_msmt17_frozen'] + A_RUNS + B_RUNS:
    m = json.load(open(os.path.join(R, run, 'metrics.json')))
    out['eval_sha256'][run] = [m['eval_sha256'], m['common_sha256']]
    assert len(m['cells']) == len(COND) * len(H), f'{run} incomplete: {len(m["cells"])} cells'

identical_any = False
for c in COND:
    for h in H:
        cell = f'{c}_{h}'
        base_ap, base_r1, pid = load('base_msmt17_frozen', cell)
        As = [load(r, cell) for r in A_RUNS]; Bs = [load(r, cell) for r in B_RUNS]
        for (a, _, p1), (b, _, p2) in zip(As, Bs):
            assert (p1 == pid).all() and (p2 == pid).all()
            if np.array_equal(a, b):
                identical_any = True
        A_ap = np.mean([x[0] for x in As], 0); B_ap = np.mean([x[0] for x in Bs], 0)
        A_r1 = np.mean([x[1] for x in As], 0); B_r1 = np.mean([x[1] for x in Bs], 0)
        dmap, ci = boot_delta(B_ap - A_ap, pid)
        dr1, ci_r1 = boot_delta(B_r1 - A_r1, pid)
        per_seed = [float((Bs[i][0] - As[i][0]).mean() * 100) for i in range(len(As))]
        dA, ciA = boot_delta(A_ap - base_ap, pid)
        out['cells'][cell] = dict(base_mAP=float(base_ap.mean() * 100), base_rank1=float(base_r1.mean() * 100),
                                  A_mAP=float(A_ap.mean() * 100), B_mAP=float(B_ap.mean() * 100),
                                  A_rank1=float(A_r1.mean() * 100), B_rank1=float(B_r1.mean() * 100),
                                  dmap_B_minus_A=dmap, dmap_ci95=ci, drank1_B_minus_A=dr1, drank1_ci95=ci_r1,
                                  dmap_per_seed=per_seed, dmap_A_minus_base=dA, dmap_A_minus_base_ci95=ciA,
                                  n_query=int(len(pid)), n_ids=int(len(np.unique(pid))))

# primary decision cell: mean of dim_gray_48 and dim_gray_64, per query
dd = []
for h in (48, 64):
    As = [load(r, f'dim_gray_{h}')[0] for r in A_RUNS]; Bs = [load(r, f'dim_gray_{h}')[0] for r in B_RUNS]
    dd.append(np.mean(Bs, 0) - np.mean(As, 0))
pid = load('A_s1', 'clean_128')[2]
pm, pci = boot_delta(np.mean(dd, 0), pid)
clean = out['cells']['clean_128']['dmap_B_minus_A']
adopt = pm >= 2.0 and pci[0] > 0 and clean >= -1.0
max_gain = max(v['dmap_B_minus_A'] for v in out['cells'].values())
out['primary'] = dict(cell='mean(dim_gray_48, dim_gray_64)', dmap=pm, ci95=pci, clean128_dmap=clean,
                      rule='adopt B iff dmap>=2 and CI excludes 0 and clean128 dmap>=-1', adopt_B=bool(adopt),
                      kill_rule_fired=not adopt)
out['alarms'] = dict(A_B_identical_any_cell=identical_any, max_B_minus_A=max_gain, over_15=max_gain > 15,
                     base_clean128_mAP=out['cells']['clean_128']['base_mAP'])

# age slice (secondary): base and chosen arm, per age class
chosen = B_RUNS if adopt else A_RUNS
ages = np.array([age[str(p)] for p in pid])
out['age_slice'] = {}
for cell in ['clean_128', 'clean_64', 'dim_64', 'dim_gray_64', 'dim_nir_64']:
    b_ap, b_r1, _ = load('base_msmt17_frozen', cell)
    ch_r1 = np.mean([load(r, cell)[1] for r in chosen], 0); ch_ap = np.mean([load(r, cell)[0] for r in chosen], 0)
    row = {}
    for a in ['young', 'teenager', 'adult', 'old']:
        m = ages == a; nid = len(np.unique(pid[m]))
        r = dict(n_query=int(m.sum()), n_ids=int(nid))
        if nid >= 20:
            r['base_rank1'], r['base_rank1_ci95'] = boot_delta(b_r1[m], pid[m])
            r['chosen_rank1'], r['chosen_rank1_ci95'] = boot_delta(ch_r1[m], pid[m])
            r['chosen_mAP'] = float(ch_ap[m].mean() * 100)
        else:
            r['note'] = 'under 20 query identities: no interval'
            r['base_rank1_point'] = float(b_r1[m].mean() * 100) if m.any() else None
        row[a] = r
    out['age_slice'][cell] = row

json.dump(out, open(os.path.join(R, 'ab_compare.json'), 'w'), indent=1)
print('PRIMARY', json.dumps(out['primary'])); print('ALARMS', json.dumps(out['alarms']))
print(f"{'cell':16}{'base':>7}{'A':>7}{'B':>7}{'B-A':>7}  ci95          per-seed")
for cell, v in out['cells'].items():
    print(f"{cell:16}{v['base_mAP']:7.1f}{v['A_mAP']:7.1f}{v['B_mAP']:7.1f}{v['dmap_B_minus_A']:7.2f}  "
          f"[{v['dmap_ci95'][0]:5.2f},{v['dmap_ci95'][1]:5.2f}]  {v['dmap_per_seed'][0]:.2f} {v['dmap_per_seed'][1]:.2f}")
