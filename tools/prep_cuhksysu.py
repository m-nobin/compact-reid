"""CUHK-SYSU scene images -> identity crops in Market-1501 naming (every box of every identity in annotation/Person.mat)."""
import os, sys
from concurrent.futures import ThreadPoolExecutor
import scipy.io as sio
from PIL import Image
src, dst = sys.argv[1], sys.argv[2]
pm = img = None
for r, _, f in os.walk(src, followlinks=True):
    if "Person.mat" in f:
        pm = os.path.join(r, "Person.mat")
    if os.path.basename(r) == "SSM":
        img = r
assert pm and img, (pm, img)
by = {}
for p in sio.loadmat(pm, squeeze_me=True, struct_as_record=False)["Person"]:
    pid = int(str(p.idname)[1:])
    sc = p.scene if hasattr(p.scene, "__len__") else [p.scene]
    for j, s in enumerate(sc):
        by.setdefault(str(s.imname), []).append((pid, j) + tuple(int(v) for v in s.idlocate))
ids = sorted({b[0] for v in by.values() for b in v})
probe = set(ids[:300])                      # sanity split only (these identities are also in training): never reported
for d in ("bounding_box_train", "query", "bounding_box_test"):
    os.makedirs(os.path.join(dst, d), exist_ok=True)
def one(kv):
    name, boxes = kv
    im = Image.open(os.path.join(img, name)).convert("RGB")
    for pid, j, x, y, w, h in boxes:
        c = im.crop((max(x, 0), max(y, 0), x + w, y + h))
        stem = name.rsplit(".", 1)[0]
        c.save(os.path.join(dst, "bounding_box_train", f"{pid:05d}_c1s1_{j:03d}_{stem}.jpg"), quality=95)
        if pid in probe:
            sub, cam = ("query", 1) if j == 0 else ("bounding_box_test", 2)
            c.save(os.path.join(dst, sub, f"{pid:05d}_c{cam}s1_{j:03d}_{stem}.jpg"), quality=95)
    return len(boxes)
with ThreadPoolExecutor(8) as ex:
    n = sum(ex.map(one, by.items()))
print(f"CS_OK {len(ids)} identities, {n} crops, {len(by)} scene images")
