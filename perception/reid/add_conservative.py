"""Add a conservative p_recognise block (zero-shot cross-domain base model) next to the selected model's block."""
import json, os
import numpy as np
S = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'reid'); R = os.path.join(S, 'results')
REGIME = {'day': 'clean', 'dusk': 'dim', 'night_colour': 'dim_strong', 'infrared': 'dim_nir'}
H = [24, 32, 48, 64, 96, 128]
def boot(v, pid, reps=2000, seed=0):
    u, inv = np.unique(pid, return_inverse=True); s = np.bincount(inv, weights=v); c = np.bincount(inv).astype(float)
    w = np.random.RandomState(seed).multinomial(len(u), np.ones(len(u)) / len(u), size=reps); b = (w @ s) / (w @ c)
    return [round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
p = os.path.join(S, 'contracts', 'pod_table.reid.json'); t = json.load(open(p))
pr, ci = {}, {}
for reg, cond in REGIME.items():
    pr[reg], ci[reg] = [], []
    for h in H:
        z = np.load(os.path.join(R, 'base_msmt17_frozen', 'perquery', f'{cond}_{h}.npz')); r1 = z['rank1_hit'].astype(float)
        pr[reg].append(round(float(r1.mean()), 4)); ci[reg].append(boot(r1, z['q_pid']))
t['p_recognise_conservative'] = pr; t['ci95_conservative'] = ci
t['conservative_source'] = ('Zero-shot CLIP-ReID MSMT17 (never trained on Market, never saw the night transforms): cross-domain, '
    'closer to deploying on a new city camera. The main p_recognise block comes from B_s2, fine-tuned on Market with the same '
    'synthetic night transforms used to build the test cells, so it is an optimistic upper bound. Suggest the planner uses the '
    'conservative block by default and the main block as the optimistic sensitivity case.')
json.dump(t, open(p, 'w'), indent=1); print(json.dumps(pr))
