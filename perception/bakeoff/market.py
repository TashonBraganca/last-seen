"""Market-1501 splits, published attributes, and multi-query support."""

import hashlib
import io
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT.parent / "reid"
UPPER = tuple("black white red purple yellow gray blue green".split())
LOWER = tuple("black white pink purple yellow gray blue green brown".split())
AGES = ((1, "young"), (2, "teenager"), (3, "adult"), (4, "old"), (0, "unknown"))


@dataclass(frozen=True)
class Crops:
    images: np.ndarray
    pid: np.ndarray
    camera: np.ndarray
    name: np.ndarray

    def take(self, index):
        return Crops(self.images[index], self.pid[index], self.camera[index], self.name[index])

    def __len__(self):
        return len(self.pid)


def read_split(data, prefix=""):
    keys = ["imgs", "pids", "cams", "names"]
    return Crops(*(data[prefix + k] for k in keys))


def split_validation():
    """Hold out the first crop per cross-camera group and up to two support crops."""
    with np.load(ROOT / "data/train.npz", allow_pickle=False) as data:
        train = read_split(data)
    train_ids = set(map(int, train.pid))
    with np.load(ROOT / "data/test.npz", allow_pickle=False) as data:
        test_ids = (set(map(int, data["q_pids"])) | set(map(int, data["g_pids"]))) - {-1, 0}
    assert not train_ids.intersection(test_ids)
    val_ids = json.loads((ROOT / "validation_ids.json").read_text())["val_ids"]
    assert len(set(val_ids)) == 100 and set(val_ids).issubset(train_ids)
    by_identity = defaultdict(list)
    for index in np.flatnonzero(np.isin(train.pid, val_ids)):
        by_identity[int(train.pid[index])].append(index)
    query, support, gallery = [], [], []
    for indices in by_identity.values():
        by_camera = defaultdict(list)
        for index in indices:
            by_camera[int(train.camera[index])].append(index)
        for camera_indices in by_camera.values():
            if len(by_camera) < 2 or len(camera_indices) < 2:
                gallery.extend(camera_indices)
                continue
            query.append(camera_indices[0])
            end = min(3, len(camera_indices) - 1)
            support.extend(camera_indices[1:end])
            gallery.extend(camera_indices[end:])
    query = train.take(sorted(query))
    support = train.take(sorted(support))
    gallery = train.take(sorted(gallery))
    assert len(set(query.name) & set(gallery.name)) == 0
    assert len(set(support.name) & set(gallery.name)) == 0
    return query, gallery, support


def split_test():
    with np.load(ROOT / "data/test.npz", allow_pickle=False) as data:
        query = read_split(data, "q_")
        gallery = read_split(data, "g_")
    gallery = gallery.take(gallery.pid != -1)
    assert len(query) == 3368 and len(gallery) == 15913
    assert (query.pid > 0).all() and (gallery.pid >= 0).all()
    return query, gallery


def test_support(query):
    """Use gt_bbox like Market's multi-query protocol, with the query counted once."""
    groups = set(zip(query.pid, query.camera))
    q_names = set(query.name)
    images, pids, cameras, names = [], [], [], []
    by_group_hashes = defaultdict(set)
    path = REFERENCE / "data/Market-1501-v15.09.15.zip"
    with ZipFile(path) as archive:
        for path in archive.namelist():
            if "/query/" not in path or not path.endswith(".jpg"):
                continue
            name = path.rsplit("/", 1)[-1]
            pid, cam = parse_name(name)
            by_group_hashes[pid, cam].add(hashlib.sha256(archive.read(path)).digest())
        for path in sorted(archive.namelist()):
            if "/gt_bbox/" not in path or not path.endswith(".jpg"):
                continue
            name = path.rsplit("/", 1)[-1]
            pid, cam = parse_name(name)
            if (pid, cam) not in groups or name in q_names:
                continue
            content = archive.read(path)
            digest = hashlib.sha256(content).digest()
            if digest in by_group_hashes[pid, cam]:
                continue
            by_group_hashes[pid, cam].add(digest)
            with Image.open(io.BytesIO(content)) as image:
                image = image.convert("RGB")
                if image.size != (64, 128):
                    image = image.resize((64, 128), Image.Resampling.BILINEAR)
                images.append(np.asarray(image))
            pids.append(pid)
            cameras.append(cam)
            names.append(name)
    return Crops(np.stack(images), np.asarray(pids), np.asarray(cameras), np.asarray(names))


def parse_name(name):
    pid, camera, *_ = name.split("_")
    return int(pid), int(camera[1])


def attributes(split):
    labels = loadmat(ROOT / "data/market_attribute.mat", simplify_cells=True)["market_attribute"]
    attrs = labels["train" if split == "validation" else "test"]
    pids = np.asarray(attrs["image_index"], dtype=int)
    age = np.asarray(attrs["age"], dtype=int)
    assert len(set(pids)) == len(pids) and np.isin(age, (1, 2, 3, 4)).all()
    up = one_colour(attrs, "up", UPPER)
    down = one_colour(attrs, "down", LOWER)
    return dict(zip(pids, zip(age, up, down)))


def one_colour(attrs, prefix, colours):
    positive = np.column_stack([attrs[prefix + name] == 2 for name in colours])
    count = positive.sum(1)
    return np.where(count == 1, positive.argmax(1), -1)

