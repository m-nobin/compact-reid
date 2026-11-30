"""Datasets, image caches and GPU-side augmentation.

All images are cached once as uint8 arrays at 256x128 (N x 3 x H x W) in a .npy file.
Training and evaluation read that cache, so JPEG decoding never slows the GPU down,
and two training processes on Kaggle's two T4s can share the same file.
"""
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

H, W = 256, 128
_PAT = re.compile(r"([-\d]+)_c(\d+)")


# --------------------------------------------------------------------------- parsing
def find_market_root(base):
    """Return the folder that holds bounding_box_train / bounding_box_test / query."""
    for root, dirs, _ in os.walk(base):
        if "bounding_box_train" in dirs and "query" in dirs and "bounding_box_test" in dirs:
            return root
    raise FileNotFoundError(f"No Market-style dataset (bounding_box_train, bounding_box_test, query) under {base}")


def parse_market_dir(folder, relabel=False):
    """Market-1501 / CUHK03-NP naming: <pid>_c<cam>... Junk images (pid -1) are skipped."""
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith((".jpg", ".png", ".jpeg")))
    items = []
    for f in files:
        m = _PAT.search(f)
        if not m:
            continue
        pid, cam = int(m.group(1)), int(m.group(2))
        if pid == -1:
            continue
        items.append((os.path.join(folder, f), pid, cam - 1))
    if relabel:
        pids = sorted({p for _, p, _ in items})
        lut = {p: i for i, p in enumerate(pids)}
        items = [(a, lut[p], c) for a, p, c in items]
    return items


def find_msmt17_root(base):
    for root, _, files in os.walk(base):
        if "list_query.txt" in files and "list_gallery.txt" in files:
            return root
    raise FileNotFoundError(f"No MSMT17 list files under {base}")


def parse_msmt17(root, split):
    """MSMT17 (V1 or V2) list format: '<rel path> <pid>' with camera in the file name."""
    sub = {"train": ["list_train.txt", "list_val.txt"], "query": ["list_query.txt"], "gallery": ["list_gallery.txt"]}[split]
    img_dir = None
    for cand in ("mask_train_v2", "train") if split == "train" else ("mask_test_v2", "test"):
        if os.path.isdir(os.path.join(root, cand)):
            img_dir = os.path.join(root, cand)
            break
    items = []
    for lst in sub:
        path = os.path.join(root, lst)
        if not os.path.exists(path):
            continue
        with open(path) as fh:
            for line in fh:
                rel, pid = line.strip().split()
                cam = int(rel.split("_")[2]) if rel.count("_") >= 2 else 0
                items.append((os.path.join(img_dir, rel), int(pid), cam - 1))
    if split == "train":
        pids = sorted({p for _, p, _ in items})
        lut = {p: i for i, p in enumerate(pids)}
        items = [(a, lut[p], c) for a, p, c in items]
    return items


def load_split(dataset_root, split, fmt="market"):
    """split in {train, query, gallery}. Returns list of (path, pid, camid)."""
    if fmt == "msmt17":
        return parse_msmt17(find_msmt17_root(dataset_root), split)
    root = find_market_root(dataset_root)
    folder = {"train": "bounding_box_train", "query": "query", "gallery": "bounding_box_test"}[split]
    return parse_market_dir(os.path.join(root, folder), relabel=(split == "train"))


# --------------------------------------------------------------------------- cache
def _load_one(path):
    img = Image.open(path).convert("RGB").resize((W, H), Image.BILINEAR)  # same as CLIP-ReID test transform (T.Resize default)
    return np.asarray(img, dtype=np.uint8).transpose(2, 0, 1)


def build_cache(items, out_npy, workers=8):
    """Decode every image once to a uint8 array saved as .npy, with a JSON sidecar of labels."""
    meta_path = out_npy.replace(".npy", ".json")
    if os.path.exists(out_npy) and os.path.exists(meta_path):
        return out_npy
    os.makedirs(os.path.dirname(out_npy) or ".", exist_ok=True)
    arr = np.lib.format.open_memmap(out_npy, mode="w+", dtype=np.uint8, shape=(len(items), 3, H, W))
    with ThreadPoolExecutor(workers) as ex:
        for i, a in enumerate(ex.map(_load_one, [p for p, _, _ in items])):
            arr[i] = a
    arr.flush()
    with open(meta_path, "w") as fh:
        json.dump({"paths": [p for p, _, _ in items], "pids": [int(p) for _, p, _ in items],
                   "camids": [int(c) for _, _, c in items]}, fh)
    return out_npy


class CachedSplit:
    """A cached split: images (uint8 memmap), pids, camids, paths."""

    def __init__(self, npy_path, in_memory=None):
        arr = np.load(npy_path, mmap_mode="r")
        if in_memory is None:  # keep small splits in RAM, read big ones (e.g. MSMT17 gallery) from disk
            in_memory = arr.nbytes < 4e9
        self.images = torch.from_numpy(np.array(arr)) if in_memory else arr
        with open(npy_path.replace(".npy", ".json")) as fh:
            meta = json.load(fh)
        self.paths, self.pids, self.camids = meta["paths"], np.array(meta["pids"]), np.array(meta["camids"])

    def __len__(self):
        return len(self.pids)

    def batch(self, idx, device):
        x = self.images[idx]
        if not torch.is_tensor(x):
            x = torch.from_numpy(np.ascontiguousarray(x))
        return x.to(device, non_blocking=True).float().div_(255.0)


def prepare_dataset(dataset_root, cache_dir, name, fmt="market", splits=("train", "query", "gallery")):
    """Build caches for the requested splits; return dict split -> npy path."""
    out = {}
    for s in splits:
        items = load_split(dataset_root, s, fmt)
        out[s] = build_cache(items, os.path.join(cache_dir, f"{name}_{s}.npy"))
        print(f"[data] {name}/{s}: {len(items)} images, {len({p for _, p, _ in items})} identities")
    return out


# --------------------------------------------------------------------------- sampling
class PKSampler:
    """P identities x K images per batch (standard ReID triplet sampling)."""

    def __init__(self, pids, p=16, k=4, seed=0):
        self.p, self.k = p, k
        self.rng = np.random.default_rng(seed)
        self.index = {}
        for i, pid in enumerate(pids):
            self.index.setdefault(int(pid), []).append(i)
        self.ids = list(self.index)

    def epoch(self):
        chunks = []
        for pid in self.ids:
            idx = self.index[pid]
            idx = self.rng.choice(idx, size=max(self.k, len(idx) // self.k * self.k), replace=len(idx) < self.k)
            self.rng.shuffle(idx)
            chunks += [(pid, idx[i:i + self.k]) for i in range(0, len(idx), self.k)]
        order = self.rng.permutation(len(chunks))
        batches, cur, used = [], [], set()
        for j in order:
            pid, c = chunks[j]
            if pid in used:
                continue
            cur.append(c)
            used.add(pid)
            if len(cur) == self.p:
                batches.append(np.concatenate(cur))
                cur, used = [], set()
        return batches


class GraphSampler:
    """Hard-identity batches (after the graph sampler of Liao and Shao, CVPR 2022). Each batch holds an anchor identity,
    its nearest identities under the current model (a share `frac` of the P-1 other slots) and random identities for the
    rest, K images each. The site only needs its own images. `steps` batches make one epoch."""

    def __init__(self, pids, p=16, k=4, seed=0, frac=1.0):
        self.p, self.k, self.frac = p, k, frac
        self.rng = np.random.default_rng(seed)
        self.index = {}
        for i, pid in enumerate(pids):
            self.index.setdefault(int(pid), []).append(i)
        self.ids = list(self.index)

    def probes(self):
        """One random image index per identity, in the order of self.ids."""
        return np.array([self.rng.choice(self.index[c]) for c in self.ids])

    def epoch(self, class_feats, steps):
        """class_feats: C x D tensor (L2-normalised), row i = identity self.ids[i]."""
        C = len(self.ids)
        n_near = int(round(self.frac * (self.p - 1)))
        sim = class_feats @ class_feats.T
        sim.fill_diagonal_(-2.0)
        near = sim.topk(max(n_near, 1), dim=1).indices.cpu().numpy()
        anchors = self.rng.permutation(C)
        if steps > C:
            anchors = np.concatenate([anchors] + [self.rng.permutation(C) for _ in range(steps // C)])
        batches = []
        for a in anchors[:steps]:
            cls = [int(a)] + [int(j) for j in near[a][:n_near]]
            while len(cls) < self.p:
                j = int(self.rng.integers(C))
                if j not in cls:
                    cls.append(j)
            idx = [self.rng.choice(self.index[self.ids[j]], self.k, replace=len(self.index[self.ids[j]]) < self.k) for j in cls]
            batches.append(np.sort(np.concatenate(idx)))
        return batches


# --------------------------------------------------------------------------- augmentation (GPU)
def gpu_augment(x, flip_p=0.5, pad=10, erase_p=0.5, generator=None):
    """x: B x 3 x H x W in [0, 1] on GPU. Flip, pad-and-crop, random erasing (TransReID recipe)."""
    b, _, h, w = x.shape
    dev = x.device
    flip = torch.rand(b, device=dev) < flip_p
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    xp = F.pad(x, (pad, pad, pad, pad))
    oy = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    ox = torch.randint(0, 2 * pad + 1, (b,)).tolist()
    x = torch.stack([xp[i, :, oy[i]:oy[i] + h, ox[i]:ox[i] + w] for i in range(b)])
    for i in range(b):
        if np.random.rand() > erase_p:
            continue
        for _ in range(100):
            area = h * w * np.random.uniform(0.02, 0.4)
            ratio = np.exp(np.random.uniform(np.log(0.3), np.log(3.3)))
            eh, ew = int(round((area * ratio) ** 0.5)), int(round((area / ratio) ** 0.5))
            if eh < h and ew < w:
                y0, x0 = np.random.randint(0, h - eh), np.random.randint(0, w - ew)
                x[i, :, y0:y0 + eh, x0:x0 + ew] = torch.rand(3, eh, ew, device=dev)
                break
    return x


def photo_norm(x, mean=0.45, std=0.22):
    """Per-image photometric standardisation: every colour channel of every image is shifted and scaled to the same
    mean and spread. Removes each camera's brightness, contrast and colour cast without any statistics from other
    images, so it can run on a single frame on the device. x: B x 3 x H x W in [0, 1]."""
    m = x.mean((2, 3), keepdim=True)
    sd = x.std((2, 3), keepdim=True)
    return ((x - m) / (sd + 1e-3) * std + mean).clamp(0, 1)


# --------------------------------------------------------------------------- synthetic data (smoke tests)
def make_synthetic_market(root, n_train_ids=24, n_test_ids=20, per_id=6, cams=6, seed=0):
    """Tiny fake Market-1501 folder so the whole pipeline can be smoke-tested without real data."""
    rng = np.random.default_rng(seed)
    base = os.path.join(root, "Market-1501-synthetic")
    for d in ("bounding_box_train", "bounding_box_test", "query"):
        os.makedirs(os.path.join(base, d), exist_ok=True)

    def person(pid, cam, j):
        r = np.random.default_rng(pid * 1000 + cam * 10 + j)
        img = (r.uniform(40, 200, (3,)) * np.ones((128, 64, 3))).astype(np.uint8)  # background
        top = np.array([(pid * 37) % 255, (pid * 91) % 255, (pid * 53) % 255], dtype=np.uint8)
        bot = np.array([(pid * 17) % 255, (pid * 29) % 255, (pid * 71) % 255], dtype=np.uint8)
        ox = int(r.integers(8, 20))
        img[10:22, ox + 10:ox + 26] = 220  # head
        img[22:70, ox:ox + 36] = top
        img[70:120, ox + 4:ox + 32] = bot
        img = np.clip(img.astype(int) + r.integers(-20, 20, img.shape), 0, 255).astype(np.uint8)
        return Image.fromarray(img)

    for pid in range(1, n_train_ids + 1):
        for j in range(per_id):
            cam = int(rng.integers(1, cams + 1))
            person(pid, cam, j).save(os.path.join(base, "bounding_box_train", f"{pid:04d}_c{cam}s1_{j:06d}_00.jpg"))
    for pid in range(1001, 1001 + n_test_ids):
        for j in range(per_id):
            cam = (j % cams) + 1
            d = "query" if j == 0 else "bounding_box_test"
            person(pid, cam, j).save(os.path.join(base, d, f"{pid:04d}_c{cam}s1_{j:06d}_00.jpg"))
    return base
