"""Build visible->thermal matching sets from LLVIP TEST (read only).
Boxes in consecutive frames of a scene are linked by IoU (Hungarian) into short pseudo-identity tracks.
Outputs crops (uint8, 256x128) for each track at frame offsets 0..KMAX, plus stats and montages."""
import os, sys, glob, json, collections
import xml.etree.ElementTree as ET
import numpy as np
from PIL import Image
from scipy.optimize import linear_sum_assignment

D = os.path.join(os.environ.get('LAST_SEEN_WORK_DIR', 'artifacts'), 'detect', 'data', 'LLVIP')
OUT = sys.argv[1]
SPLIT = sys.argv[2] if len(sys.argv) > 2 else 'test'
KS = [0, 1, 5, 10, 20, 40]
MIN_H = 80          # px; skip tiny boxes
IOU_LINK = 0.4
os.makedirs(OUT, exist_ok=True)

frames = sorted(os.path.basename(p)[:-4] for p in glob.glob(f'{D}/visible/{SPLIT}/*.jpg'))
boxes = {}
for f in frames:
    r = ET.parse(f'{D}/Annotations/{f}.xml').getroot()
    bb = []
    for o in r.findall('object'):
        if o.find('name').text != 'person':
            continue
        b = o.find('bndbox')
        x1, y1, x2, y2 = (int(float(b.find(k).text)) for k in ('xmin', 'ymin', 'xmax', 'ymax'))
        bb.append((x1, y1, x2, y2, int(o.find('truncated').text)))
    boxes[f] = bb

def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy
    return i / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i + 1e-9)

# link
tracks = []           # list of lists of (frame, box)
active = {}           # box index in prev frame -> track id
prev_f, prev_b = None, []
gaps = collections.Counter()
for f in frames:
    scene, idx = f[:2], int(f[2:])
    cur = boxes[f]
    new_active = {}
    if prev_f is not None and prev_f[:2] == scene and int(prev_f[2:]) == idx - 1 and prev_b and cur:
        M = np.array([[iou(a, b) for b in cur] for a in prev_b])
        r, c = linear_sum_assignment(-M)
        for i, j in zip(r, c):
            if M[i, j] >= IOU_LINK and i in active:
                tid = active[i]; tracks[tid].append((f, cur[j])); new_active[j] = tid
    elif prev_f is not None:
        gaps[(prev_f[:2] == scene, idx - int(prev_f[2:]) if prev_f[:2] == scene else None)] += 1
    for j, b in enumerate(cur):
        if j not in new_active:
            tracks.append([(f, b)]); new_active[j] = len(tracks) - 1
    active, prev_f, prev_b = new_active, f, cur

lens = np.array([len(t) for t in tracks])
print('frames', len(frames), 'boxes', sum(len(v) for v in boxes.values()), 'tracks', len(tracks),
      'len pctl 50/90/max', np.percentile(lens, 50), np.percentile(lens, 90), lens.max(), 'frame gaps', dict(gaps))

# displacement in box widths at offset k (pose/position change proxy)
stats = {}
for k in KS[1:]:
    disp, n = [], 0
    for t in tracks:
        if len(t) > k:
            a, b = t[0][1], t[k][1]
            w = a[2] - a[0]
            disp.append(np.hypot((a[0] + a[2] - b[0] - b[2]) / 2, (a[1] + a[3] - b[1] - b[3]) / 2) / max(w, 1)); n += 1
    stats[k] = dict(n_tracks=n, median_disp_boxwidths=float(np.median(disp)) if disp else None)
print('offset stats', stats)

def ok(b):
    return (b[3] - b[1]) >= MIN_H and not b[4]

def crop(mod, f, b):
    im = Image.open(f'{D}/{mod}/{SPLIT}/{f}.jpg').convert('RGB')
    return np.asarray(im.crop(b[:4]).resize((128, 256), Image.BILINEAR))

# one record per track: crops at each offset k where available and box valid
recs = []
for tid, t in enumerate(tracks):
    if not ok(t[0][1]):
        continue
    rec = dict(tid=tid, scene=t[0][0][:2], f0=t[0][0], len=len(t), offsets={})
    for k in KS:
        if len(t) > k and ok(t[k][1]):
            rec['offsets'][k] = t[k]
    recs.append(rec)
print('usable tracks (first box >= %d px, not truncated)' % MIN_H, len(recs))

vis0 = np.stack([crop('visible', r['f0'], r['offsets'][0][1]) for r in recs])
out = dict(tid=np.array([r['tid'] for r in recs]), scene=np.array([r['scene'] for r in recs]),
           f0=np.array([r['f0'] for r in recs]), vis0=vis0)
for k in KS:
    have = np.array([k in r['offsets'] for r in recs])
    th = np.zeros((len(recs), 256, 128, 3), np.uint8)
    for i, r in enumerate(recs):
        if k in r['offsets']:
            f, b = r['offsets'][k]; th[i] = crop('infrared', f, b)
    out[f'th{k}'] = th; out[f'have{k}'] = have
    print(f'k={k}: tracks with valid thermal crop {int(have.sum())}')
np.savez(os.path.join(OUT, f'llvip_{SPLIT}_tracks.npz'), **out)
json.dump(dict(split=SPLIT, n_frames=len(frames), n_tracks=len(tracks), n_usable=len(recs), min_h=MIN_H,
               iou_link=IOU_LINK, offset_stats=stats, frame_gaps={str(k): v for k, v in gaps.items()}),
          open(os.path.join(OUT, f'llvip_{SPLIT}_tracks.json'), 'w'), indent=1)

# montage: 8 random long tracks: visible t0 | thermal t0 | thermal t+10 | visible t+10 | thermal t+40
rng = np.random.RandomState(0)
long_ = [i for i, r in enumerate(recs) if 40 in r['offsets'] and 10 in r['offsets']]
pick = rng.choice(long_, min(8, len(long_)), replace=False) if long_ else []
rows = []
for i in pick:
    r = recs[i]
    f10, b10 = r['offsets'][10]
    rows.append(np.concatenate([vis0[i], out['th0'][i], out['th10'][i], crop('visible', f10, b10), out['th40'][i]], 1))
if rows:
    Image.fromarray(np.concatenate(rows, 0)).resize((5 * 64, len(rows) * 128)).save(os.path.join(OUT, f'llvip_{SPLIT}_track_montage.png'))
print('done')
