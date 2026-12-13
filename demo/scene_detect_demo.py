# Real-time demo: RF-DETR Large (COCO weights) runs live on LLVIP test sequence 26 (colour + thermal),
# in the dataset's frame order. Each output frame is shown for exactly as long as the model took on it,
# so playback speed equals real processing speed (no speed-up). Green = detected, red = missed labelled person.
import sys, time, json, xml.etree.ElementTree as ET
sys.path.append("/root/lastseen_demo/venv/lib/python3.11/site-packages")
from pathlib import Path
import numpy as np, torch
torch.cuda.set_per_process_memory_fraction(4.0 / 46.0)
from PIL import Image, ImageDraw, ImageFont
from rfdetr import RFDETRLarge
L = Path("/dev/shm/last-seen-hack/detect/data/LLVIP"); W = "/dev/shm/last-seen-hack/detect/weights/rf-detr-large-2026.pth"
import sys as _s; RUN=_s.argv[1]; LO,HI=_s.argv[2],_s.argv[3]; OUT = Path("/root/lastseen_demo/scene_"+RUN); FR = OUT / "frames"; FR.mkdir(parents=True, exist_ok=True)
ids = [s for s in sorted(p.stem for p in (L / "infrared/test").glob(RUN+"*.jpg")) if LO <= s <= HI]
m = RFDETRLarge(pretrain_weights=W, device="cuda")
def gt(i):
    r = ET.parse(L / "Annotations" / f"{i}.xml").getroot(); b = []
    for o in r.iter("object"):
        bb = o.find("bndbox"); b.append([float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")])
    return np.array(b, dtype=np.float32).reshape(-1, 4)
def iou(a, b):
    if len(a) == 0 or len(b) == 0: return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0]); y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2]); y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None); ar = lambda z: (z[:, 2] - z[:, 0]) * (z[:, 3] - z[:, 1])
    return inter / (ar(a)[:, None] + ar(b)[None, :] - inter + 1e-9)
F = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 40); Fs = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 30)
# warm-up (not recorded)
w = Image.open(L / "visible/test" / f"{ids[0]}.jpg").convert("RGB")
for _ in range(3): m.predict([w, w], threshold=0.55)
torch.cuda.synchronize()
tot = {"vis": [0, 0], "ir": [0, 0]}; durs = []; t_start = time.perf_counter()
for n, i in enumerate(ids):
    t0 = time.perf_counter()
    vis = Image.open(L / "visible/test" / f"{i}.jpg").convert("RGB"); ir = Image.open(L / "infrared/test" / f"{i}.jpg").convert("RGB")
    dets = m.predict([vis, ir], threshold=0.55); torch.cuda.synchronize()
    t1 = time.perf_counter(); ms = (t1 - t0) * 1000
    g = gt(i); lum = np.asarray(vis.convert("L")).mean(); light = "DAY" if lum >= 90 else ("DUSK" if lum >= 45 else "NIGHT")
    panels = []
    for im, d, key, name in ((vis, dets[0], "vis", "Colour camera"), (ir, dets[1], "ir", "Thermal camera")):
        p = d.xyxy[d.class_id == 1]
        hit = (iou(g, p).max(1) >= 0.5) if len(p) else np.zeros(len(g), bool)
        tot[key][0] += int(hit.sum()); tot[key][1] += len(g)
        dr = ImageDraw.Draw(im)
        for b in p: dr.rectangle(b.tolist(), outline=(0, 255, 0), width=6)
        for b, h in zip(g, hit):
            if not h: dr.rectangle(b.tolist(), outline=(255, 40, 40), width=6)
        dr.rectangle([0, 0, 1280, 64], fill=(0, 0, 0))
        dr.text((14, 10), f"{name}: found {int(hit.sum())}/{len(g)}   running {100*tot[key][0]/max(1,tot[key][1]):.0f}%", fill=(255, 255, 255), font=F)
        panels.append(im.resize((960, 768)))
    c = Image.new("RGB", (1920, 824), (0, 0, 0)); c.paste(panels[0], (0, 56)); c.paste(panels[1], (960, 56))
    ImageDraw.Draw(c).text((14, 14), f"One camera, one continuous shot. Model: {ms:.0f} ms for both views. Frame {n+1}/{len(ids)}. Green found, red missed.", fill=(255, 220, 0), font=Fs)
    c.save(FR / f"{n:05d}.jpg", quality=90)
    durs.append(time.perf_counter() - t0)  # full wall time for this frame, including drawing
wall = time.perf_counter() - t_start
with open(OUT / "concat.txt", "w") as f:
    for n, d in enumerate(durs): f.write(f"file 'frames/{n:05d}.jpg'\nduration {d:.4f}\n")
    f.write(f"file 'frames/{len(durs)-1:05d}.jpg'\n")
json.dump({"frames": len(ids), "wall_sec": wall, "mean_ms": 1000*float(np.mean(durs)), "totals": tot}, open(OUT / "timing.json", "w"))
print("wall", round(wall, 1), "s, mean", round(1000*np.mean(durs), 1), "ms/frame", tot)
