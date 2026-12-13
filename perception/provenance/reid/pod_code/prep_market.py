"""Decode Market-1501 from the zip into uint8 arrays.
Writes train.npz (bounding_box_train only) and test.npz (query + bounding_box_test) separately,
so the training script can never read test images. Also writes the train/val ID split
and the overlap report (ID sets and md5 of image bytes)."""
import zipfile, io, hashlib, json, sys, os, collections
import numpy as np
from PIL import Image

ZIP = sys.argv[1]
OUT = sys.argv[2]          # /dev/shm/... data dir
RES = sys.argv[3]          # /workspace/... results dir
os.makedirs(OUT, exist_ok=True); os.makedirs(RES, exist_ok=True)

z = zipfile.ZipFile(ZIP)
splits = {'bounding_box_train': [], 'query': [], 'bounding_box_test': []}
for n in z.namelist():
    if not n.endswith('.jpg'):
        continue
    parts = n.split('/')
    if len(parts) != 3 or parts[1] not in splits:
        continue
    splits[parts[1]].append(n)

def load(names):
    imgs, pids, cams, md5s, base = [], [], [], [], []
    shapes = collections.Counter()
    for n in sorted(names):
        b = z.read(n)
        md5s.append(hashlib.md5(b).hexdigest())
        im = Image.open(io.BytesIO(b)).convert('RGB')
        shapes[im.size] += 1
        a = np.asarray(im)
        if a.shape != (128, 64, 3):
            a = np.asarray(im.resize((64, 128), Image.BILINEAR))
        imgs.append(a)
        f = n.split('/')[-1]
        pid = int(f.split('_')[0])
        cam = int(f.split('_')[1][1])
        pids.append(pid); cams.append(cam); base.append(f)
    return np.stack(imgs), np.array(pids), np.array(cams), md5s, base, shapes

report = {}
data = {}
for k, names in splits.items():
    imgs, pids, cams, md5s, base, shapes = load(names)
    data[k] = (imgs, pids, cams, md5s, base)
    info = dict(n_images=len(base), n_ids=int(len(set(pids.tolist()))), img_shape=list(imgs.shape),
                pil_sizes={str(s): c for s, c in shapes.items()},
                n_junk_minus1=int((pids == -1).sum()), n_distractor_0=int((pids == 0).sum()),
                cams=sorted(set(cams.tolist())), mean_pixel=float(imgs.mean()))
    report[k] = info
    print(k, info, flush=True)

tr, q, g = data['bounding_box_train'], data['query'], data['bounding_box_test']
train_ids = set(tr[1].tolist())
test_ids = (set(q[1].tolist()) | set(g[1].tolist())) - {-1, 0}
rng = np.random.RandomState(0)
ids_sorted = sorted(train_ids)
val_ids = sorted(rng.choice(ids_sorted, 100, replace=False).tolist())
fit_ids = sorted(set(ids_sorted) - set(val_ids))

md5_train = set(tr[3]); md5_test = set(q[3]) | set(g[3])
report['overlap'] = {
    'train_ids': len(train_ids), 'test_ids_excl_junk_distractor': len(test_ids),
    'train_ids_intersect_test_ids': len(train_ids & test_ids),
    'fit_ids': len(fit_ids), 'val_ids': len(val_ids),
    'fit_intersect_val': len(set(fit_ids) & set(val_ids)),
    'md5_train_unique': len(md5_train), 'md5_test_unique': len(md5_test),
    'md5_train_intersect_test': len(md5_train & md5_test),
    'md5_query_intersect_gallery': len(set(q[3]) & set(g[3])),
}
print('OVERLAP', report['overlap'], flush=True)
assert report['overlap']['train_ids_intersect_test_ids'] == 0
assert report['overlap']['fit_intersect_val'] == 0
assert report['overlap']['md5_train_intersect_test'] == 0, 'identical image bytes in train and test'

np.savez(os.path.join(OUT, 'train.npz'), imgs=tr[0], pids=tr[1], cams=tr[2], names=np.array(tr[4]))
np.savez(os.path.join(OUT, 'test.npz'), q_imgs=q[0], q_pids=q[1], q_cams=q[2], q_names=np.array(q[4]),
         g_imgs=g[0], g_pids=g[1], g_cams=g[2], g_names=np.array(g[4]))
json.dump({'seed': 0, 'val_ids': val_ids, 'fit_ids': fit_ids}, open(os.path.join(RES, 'train_val_split.json'), 'w'))
json.dump(report, open(os.path.join(RES, 'data_report.json'), 'w'), indent=1)
print('wrote', OUT, RES)
