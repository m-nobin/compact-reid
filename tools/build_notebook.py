"""Build the setup notebooks in notebooks/ from the code in this repository.

    python tools/build_notebook.py kaggle
    python tools/build_notebook.py colab

A notebook only sets things up: it writes the code into the session, finds or downloads the datasets and the public
CLIP-ReID checkpoints, builds the image caches and writes the run scripts of scripts/ into the working folder (k10.sh,
k11.sh, ...). A run is started afterwards from a cell or the console, so it stays in the foreground of the session."""
import glob
import re
import os
import sys

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["reid_pilot/__init__.py", "reid_pilot/data.py", "reid_pilot/prune.py", "reid_pilot/teacher.py",
           "reid_pilot/student.py", "reid_pilot/losses.py", "reid_pilot/evaluate.py", "reid_pilot/latency.py",
           "reid_pilot/train.py", "reid_pilot/v2.py", "reid_pilot/adapt.py", "reid_pilot/anl.py", "reid_pilot/prune_eval.py", "tools/prep_cuhksysu.py", "tools/select_mix.py", "tools/select_mix2.py"]
PLATFORM = sys.argv[1] if len(sys.argv) > 1 else "kaggle"          # kaggle | colab
OUTNAME = sys.argv[2] if len(sys.argv) > 2 else f"notebooks/compact_reid_{PLATFORM}.ipynb"
def _order(p):
    m = re.search(r"_k(\d+)_", p)
    return (0 if m else 1, int(m.group(1)) if m else 0, p)


# k4 to k9 belong to the notebook of 30 Nov (git history) and are not written into the session
_ALL = sorted((os.path.relpath(p, ROOT) for p in glob.glob(os.path.join(ROOT, "scripts", "*.sh"))
               if "kx_common" not in p and not re.search(r"_k[4-9]_", p)), key=_order)
SCRIPTS = ["scripts/kaggle_kx_common.sh"] + (sys.argv[3].split(",") if len(sys.argv) > 3 else _ALL)
RUN = sys.argv[4] if len(sys.argv) > 4 else "prep_cs()"             # last code cell
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [md("""# COMPACT-ReID: setup notebook

Setup only: writes the code, finds the datasets, downloads the public CLIP-ReID checkpoints and CUHK03-NP, builds the image caches and writes the run scripts. Run all cells once (on Kaggle: Accelerator *GPU T4 x2*, Internet *on*; on Colab: a T4 runtime), then start a script from a new cell, for example `!bash /kaggle/working/k11.sh` on Kaggle or `!bash /content/work/k11.sh` on Colab. `scripts/README.md` in the repository lists the scripts and marks the ones that read saved site models.
No target labels are used for training, model selection or calibration; they are read only to report mAP and Rank-1."""),
         code("""import os, sys, json, subprocess, zipfile, glob

CKPT_MARKET_ID = "1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7"   # ViT-CLIP-ReID, Market-1501 (CLIP-ReID README)
CKPT_MSMT_ID = "1BVaZo93kOksYLjFNH3Gf7JxIbPlWSkcO"     # ViT-CLIP-ReID, MSMT17 (CLIP-ReID README)
CUHK03NP_ID = "1pBCIAGSZ81pgvqjC-lUHtl0OYV1icgkz"      # CUHK03-NP (person-re-ranking README, Zhong et al.)

ON_KAGGLE = os.path.isdir("/kaggle/working")
WORK, INPUT, DL = ("/kaggle/working" if ON_KAGGLE else "/content/work"), "/kaggle/input", "/tmp/reid_input"
CODE, CACHE, CKPT_DIR = os.path.join(WORK, "reid-pilot"), "/tmp/reid_cache", "/tmp/reid_ckpt"
for d in (CODE, CACHE, CKPT_DIR, DL):
    os.makedirs(d, exist_ok=True)
os.chdir(CODE)
print("code:", CODE)"""),
         md("## 1. Code")]
made = set()
for f in SOURCES:
    with open(os.path.join(ROOT, f)) as fh:
        src = fh.read()
    d = os.path.dirname(f)
    if d not in made:
        cells.append(code(f"os.makedirs({d!r}, exist_ok=True)"))
        made.add(d)
    cells.append(code(f"%%writefile {f}\n{src}"))

cells += [
    md("## 2. Libraries, datasets, checkpoints, caches"),
    code("""def sh(cmd):
    print("$", cmd)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for line in p.stdout:
        if "Warning" in line or "warn(" in line:
            continue
        print(line, end="")
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")

for mod in ("gdown", "timm", "kagglehub"):
    try:
        __import__(mod)
    except ImportError:
        sh(f"pip install -q {mod}")
import torch
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count())"""),
    code("""def find_market(base):
    for root, dirs, _ in os.walk(base, followlinks=True):
        if {"bounding_box_train", "bounding_box_test", "query"} <= set(dirs) and "cuhk" not in root.lower():
            return root

def find_cuhk(base):
    for root, dirs, _ in os.walk(base, followlinks=True):
        if {"detected", "labeled"} <= set(dirs):
            return root

import gdown
MARKET = find_market(INPUT) or find_market(DL)
if not MARKET:
    import kagglehub
    os.symlink(kagglehub.dataset_download("pengcw1/market-1501"), os.path.join(DL, "market-1501"))
    MARKET = find_market(DL)
CUHK = find_cuhk(INPUT) or find_cuhk(DL)
if not CUHK:
    z = os.path.join(DL, "cuhk03-np.zip")
    gdown.download(id=CUHK03NP_ID, output=z, quiet=True)
    zipfile.ZipFile(z).extractall(os.path.join(DL, "cuhk03-np"))
    os.remove(z)
    CUHK = find_cuhk(DL)
CK_MA, CK_MS = os.path.join(CKPT_DIR, "ViT-B-16_market.pth"), os.path.join(CKPT_DIR, "ViT-B-16_msmt17.pth")
for path, fid in ((CK_MA, CKPT_MARKET_ID), (CK_MS, CKPT_MSMT_ID)):
    if not os.path.exists(path):
        gdown.download(id=fid, output=path, quiet=True)
assert MARKET and CUHK and os.path.exists(CK_MA) and os.path.exists(CK_MS), "download failed"
print("Market-1501:", MARKET)
print("CUHK03-NP:", CUHK)
print("checkpoints:", CK_MA, CK_MS)"""),
    code("""sys.path.insert(0, CODE)
from reid_pilot.data import prepare_dataset
from reid_pilot.v2 import load_generalist

prepare_dataset(MARKET, CACHE, "market")                         # decode every image once, before any parallel run
for sub in ("detected", "labeled"):
    prepare_dataset(os.path.join(CUHK, sub), CACHE, f"cuhk03{sub[0]}", splits=("query", "gallery"))
prepare_dataset(os.path.join(CUHK, "detected"), "/tmp/reid_cache_c3", "market")   # CUHK03 as a training site
INIT = os.path.join(CKPT_DIR, "clip_init.pth")                   # the original CLIP image encoder, as train.py reads it
if not os.path.exists(INIT):
    g = load_generalist(torch.device("cpu"))
    torch.save({"image_encoder." + k: v for k, v in g.state_dict().items() if k not in ("mean", "std")}, INIT)
os.environ.update(CODE=CODE, WORK=WORK, MARKET=MARKET, CUHK=CUHK, CK_MA=CK_MA, CK_MS=CK_MS, CACHE=CACHE)

def prep_cs():
    \"\"\"CUHK-SYSU as a training site: crop the identities, then build the cache (about 10 minutes).\"\"\"
    CS = os.path.join(DL, "cuhksysu")
    if not os.path.isdir(os.path.join(CS, "bounding_box_train")):
        src = next((os.path.join(INPUT, d) for d in (os.listdir(INPUT) if os.path.isdir(INPUT) else []) if "sysu" in d.lower()), None)
        if src is None:
            import kagglehub
            src = kagglehub.dataset_download("manaschaiaonon/cuhk-sysu")
        sh(f"python tools/prep_cuhksysu.py '{src}' '{CS}'")
    prepare_dataset(CS, "/tmp/reid_cache_cs", "market")
    print("PREP_CS_OK")

print("SETUP_OK", torch.cuda.device_count(), "GPUs")"""),
    md("## 3. Run scripts"),
]
for f in SCRIPTS:
    with open(os.path.join(ROOT, f)) as fh:
        src = fh.read()
    name = os.path.basename(f).replace("kaggle_", "").replace("colab_", "").replace("_common", "").split("_")[0]
    name = name if name.endswith(".sh") else name + ".sh"
    assert "'''" not in src
    cells.append(code(f"open(os.path.join(WORK, {name!r}), 'w').write(r'''{src}''')\nprint('wrote', {name!r})"))
cells.append(code("""print(sorted(os.listdir(WORK)))"""))
cells.append(md("## 4. CUHK-SYSU as a training site\n\nCrops the identities and builds the cache (about 10 minutes). "
                "Every script that trains or uses the CUHK-SYSU site needs it."))
cells.append(code(RUN))
cells.append(md("## 5. Start a run\n\nAdd a cell and start one script, for example `!bash $WORK/k11.sh` (one, two and three "
                "rounds; trains its own site models, one GPU). Each script describes its plan in its first lines. "
                "Logs go to `$WORK/logs`, results to `$WORK/e13`."))

meta = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
if PLATFORM == "colab":
    meta.update(accelerator="GPU", colab={"provenance": [], "gpuType": "T4"})
else:
    meta["kaggle"] = {"accelerator": "nvidiaTeslaT4", "isGpuEnabled": True, "isInternetEnabled": True}
nb = nbf.v4.new_notebook(cells=cells, metadata=meta)
for c in cells:
    c.pop("id", None)                 # no random ids: the same code gives the same file
nb.nbformat_minor = 4
out = os.path.join(ROOT, OUTNAME)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells", os.path.getsize(out), "bytes")
