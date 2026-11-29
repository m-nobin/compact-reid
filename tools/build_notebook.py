"""Build the self-contained Colab/Kaggle notebook for pilot 3 (COMPACT-ReID: merge, prune, calibrate)."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["reid_pilot/__init__.py", "reid_pilot/data.py", "reid_pilot/prune.py", "reid_pilot/teacher.py",
           "reid_pilot/student.py", "reid_pilot/losses.py", "reid_pilot/evaluate.py", "reid_pilot/latency.py",
           "reid_pilot/train.py", "reid_pilot/v2.py", "tools/prep_cuhksysu.py"]
md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell

cells = [md("""# Pilot 3: COMPACT-ReID (Consensus Merging, Pruning and Calibration of Tokens)

Merges the public **Market-1501** and **MSMT17** CLIP-ReID checkpoints and tests on **CUHK03-NP**, which neither saw. No MSMT17 image is used.

| Step | What it does | About (one T4) |
| --- | --- | --- |
| e5 | Two specialists: concatenated features, averaged weights, bridges | 28 min |
| e6 | Merge rules: average at several mixes, task arithmetic, TIES. Writes the merged checkpoint | 15 min |
| e7 | Which part of the update holds identity: weights the sites agree on, or disagree on | 10 min |
| students | ViT-Small by imitation, the same refreshed on unlabelled site images, and the merged model with a token scorer (12 and 8 blocks) | 70 min |
| e8 | Every trained model on every test set at 100, 50 and 35% of tokens | 10 min |

**Colab:** *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*. **Kaggle:** Accelerator *GPU T4 x2*, Internet *on*, then *Run all*. Colab's free runtime has 12 GB of RAM, so steps run one after another.
No target labels are used for training, model selection or calibration; they are read only to report mAP and Rank-1."""),
         code("""import os, sys, json, subprocess, zipfile, glob

SMOKE = os.environ.get("REID_SMOKE", "0") == "1"
STAGES = __STAGES__     # e5 two specialists, e6 merge rules (writes the merged checkpoint), e7 agreement analysis
STUDENTS = True         # train and test the deployed models after the stages
SEED = __SEED__
E2_EPOCHS, E4_EPOCHS = 12, 20
CKPT_MARKET_ID = "1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7"   # ViT-CLIP-ReID, Market-1501 (CLIP-ReID README)
CKPT_MSMT_ID = "1BVaZo93kOksYLjFNH3Gf7JxIbPlWSkcO"     # ViT-CLIP-ReID, MSMT17 (CLIP-ReID README)
CUHK03NP_ID = "1pBCIAGSZ81pgvqjC-lUHtl0OYV1icgkz"      # CUHK03-NP (person-re-ranking README, Zhong et al.)

ON_KAGGLE = os.path.isdir("/kaggle/working")
ON_COLAB = "google.colab" in sys.modules
WORK = "/kaggle/working" if ON_KAGGLE else ("/content/work" if ON_COLAB else os.path.abspath("work"))
INPUT = "/kaggle/input" if ON_KAGGLE else ("/content/input" if ON_COLAB else os.path.abspath("input"))
DL = "/tmp/reid_input" if ON_KAGGLE else INPUT    # where downloads go (/kaggle/input is read-only)
CODE, OUT, CACHE, CKPT_DIR = os.path.join(WORK, "reid-pilot"), os.path.join(WORK, "results_v2"), "/tmp/reid_cache", "/tmp/reid_ckpt"
for d in (CODE, OUT, CACHE, CKPT_DIR, DL):
    os.makedirs(d, exist_ok=True)
os.chdir(CODE)
print("code:", CODE, "| results:", OUT)"""),
         md("## 1. Code\nEach cell writes one source file.")]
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
    md("## 2. Setup: libraries, datasets and checkpoints"),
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
print("torch", torch.__version__, "| GPUs:", torch.cuda.device_count())
if not SMOKE and not torch.cuda.is_available():
    raise RuntimeError("No GPU. Colab: Runtime > Change runtime type > T4 GPU. Kaggle: Accelerator > GPU T4. Then run all again.")"""),
    code("""def find_market(base):
    for root, dirs, _ in os.walk(base, followlinks=True):   # kagglehub hands the dataset over as a symlink
        if {"bounding_box_train", "bounding_box_test", "query"} <= set(dirs) and "cuhk" not in root.lower():
            return root

def find_cuhk(base):
    for root, dirs, _ in os.walk(base, followlinks=True):
        if {"detected", "labeled"} <= set(dirs):
            return root

MARKET = CUHK = CK_MA = CK_MS = None
if not SMOKE:
    import gdown
    MARKET = find_market(INPUT) or find_market(DL)
    if not MARKET:
        try:
            import kagglehub
            src = kagglehub.dataset_download("pengcw1/market-1501")
            os.symlink(src, os.path.join(DL, "market-1501"))
        except Exception as e:
            print("kagglehub failed:", type(e).__name__, "| trying the authors' Google Drive link")
            z = os.path.join(DL, "market.zip")
            gdown.download("https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view?usp=sharing"
                           "&resourcekey=0-8nyl7K9_x37HlQm34MmrYQ", z, quiet=False, fuzzy=True)
            zipfile.ZipFile(z).extractall(os.path.join(DL, "market-1501"))
        MARKET = find_market(DL)
    CUHK = find_cuhk(INPUT) or find_cuhk(DL)
    if not CUHK:
        z = os.path.join(DL, "cuhk03-np.zip")
        gdown.download(id=CUHK03NP_ID, output=z, quiet=False)
        zipfile.ZipFile(z).extractall(os.path.join(DL, "cuhk03-np"))
        os.remove(z)
        CUHK = find_cuhk(DL)
    CK_MA, CK_MS = os.path.join(CKPT_DIR, "ViT-B-16_market.pth"), os.path.join(CKPT_DIR, "ViT-B-16_msmt17.pth")
    for path, fid in ((CK_MA, CKPT_MARKET_ID), (CK_MS, CKPT_MSMT_ID)):
        if not os.path.exists(path):
            gdown.download(id=fid, output=path, quiet=False)
    assert MARKET and CUHK, "dataset download failed"
print("Market-1501:", MARKET)
print("CUHK03-NP:", CUHK)
print("checkpoints:", CK_MA, CK_MS)"""),
    md("## 3. Run the stages\nEach stage is its own process and appends to `v2_results.json`, so an interrupted run keeps what finished. With two GPUs (Kaggle T4 x2) the student stage runs on the second GPU at the same time."),
]
cells.append(code("""import threading
sys.path.insert(0, CODE)
from reid_pilot.data import prepare_dataset, make_synthetic_market
if SMOKE:
    base = f"--smoke --cache '{CACHE}'"
else:
    prepare_dataset(MARKET, CACHE, "market")            # decode images once, before any parallel run
    for sub in ("detected", "labeled"):
        prepare_dataset(os.path.join(CUHK, sub), CACHE, f"cuhk03{sub[0]}", splits=("query", "gallery"))
    base = f"--cache '{CACHE}' --market '{MARKET}' --cuhk '{CUHK}' --ckpt_market '{CK_MA}' --ckpt_msmt '{CK_MS}'"
base += f" --e2_epochs {E2_EPOCHS} --e4_epochs {E4_EPOCHS} --seed {SEED}"

n_gpu = torch.cuda.device_count()
if n_gpu >= 2 and "e4" in STAGES and len(STAGES) > 1:    # Kaggle T4 x2: the student (e4) trains on the second GPU
    groups = [[s for s in STAGES if s != "e4"], ["e4"]]
else:
    groups = [STAGES]
print("GPUs:", n_gpu, "| stage groups:", groups)

def run_group(i, stages):
    out = OUT if len(groups) == 1 else os.path.join(OUT, f"gpu{i}")
    env = f"CUDA_VISIBLE_DEVICES={i} " if len(groups) > 1 else ""
    for st in stages:                                   # one process per stage: results are saved after each
        sh(f"{env}python -m reid_pilot.v2 {base} --out '{out}' --stages {st}")

threads = [threading.Thread(target=run_group, args=(i, g)) for i, g in enumerate(groups)]
[t.start() for t in threads]; [t.join() for t in threads]

if len(groups) > 1:                                     # merge the per-GPU result files
    merged = {}
    for i in range(len(groups)):
        part = json.load(open(os.path.join(OUT, f"gpu{i}", "v2_results.json")))
        for k, v in part.items():
            merged.setdefault(k, {}).update(v) if isinstance(v, dict) else merged.__setitem__(k, v)
    json.dump(merged, open(os.path.join(OUT, "v2_results.json"), "w"), indent=1)
print("done ->", os.path.join(OUT, "v2_results.json"))"""))
cells += [
    md("## 4. Deployed models\nA ViT-Small student by imitation, the same student refreshed on unlabelled CUHK03-NP training images, and the merged model itself with a token scorer. Then stage e8 tests each one on every test set."),
    code("""if STUDENTS:
    MERGED = os.path.join(OUT, "merged_market_msmt17.pth")
    assert SMOKE or os.path.exists(MERGED), "run stage e6 first: it writes the merged checkpoint"
    M, I = os.path.join(WORK, "results_v2_merged"), os.path.join(WORK, "results_v2_inh")
    data = f"--smoke --cache '{CACHE}'" if SMOKE else f"--data '{MARKET}' --cache '{CACHE}' --ckpt '{MERGED}'"
    T = f"python -m reid_pilot.train {data} --variant kdprune --relev attn --seed {SEED}"
    arch = "vit_tiny" if SMOKE else "vit_small"
    X = f"--extra '{CACHE}/synthetic' --extra_name site" if SMOKE else f"--extra '{CUHK}/detected' --extra_name cuhk03d_site"
    tag = f"kdprune-attn_{arch}_s{SEED}"
    sh(f"{T} --arch {arch} --epochs 20 --out '{M}'")                                   # imitation student
    sh(f"{T} --arch {arch} {X} --extra_only --epochs 10 --lr 0.002 --warmup_epochs 1 --min_steps 115 "
       f"--init '{M}/student_{tag}.pt' --tag_suffix _refresh --out '{M}'")              # refreshed on unlabelled site images
    for depth in ((12,) if SMOKE else (12, 8)):                                         # the merged model itself, with a scorer
        sh(f"{T} --arch inherit{depth} --kd_only --lr 0.001 --warmup_epochs 1 --epochs 8 --out '{I}/inh{depth}'")
    for d in [M] + sorted(glob.glob(os.path.join(I, "inh*"))):
        sh(f"python -m reid_pilot.v2 {base} --out '{d}' --stages e8")"""),
    md("## 4b. More sites (optional)\nTrains a specialist on CUHK03-NP from the original CLIP weights (labels of that site only), then merges it with the public specialists (stage e10). With `CUHKSYSU = True` it also crops CUHK-SYSU, trains a specialist on it, tests every leave-one-site-out merge (stage e11) and the site-calibrated merge (stage e12). About 20 minutes for CUHK03-NP and 50 for CUHK-SYSU on one T4."),
    code("""MORE_SITES = False      # train a CUHK03-NP specialist and merge it (stage e10)
CUHKSYSU = False        # also a CUHK-SYSU specialist (Kaggle dataset manaschaiaonon/cuhk-sysu) and stage e11
if MORE_SITES and not SMOKE:
    from reid_pilot.v2 import load_generalist
    INIT = os.path.join(CKPT_DIR, "clip_init.pth")      # the original CLIP image encoder, in the checkpoint format train.py reads
    if not os.path.exists(INIT):
        g = load_generalist(torch.device("cpu"))
        torch.save({"image_encoder." + k: v for k, v in g.state_dict().items() if k not in ("mean", "std")}, INIT)
    T = f"python -m reid_pilot.train --ckpt '{INIT}' --arch inherit12 --variant base --lr 0.001 --backbone_lr_mult 0.02 --seed {SEED}"
    S3, SC = os.path.join(WORK, "spec_c3"), os.path.join(WORK, "spec_cs")
    c3 = os.path.join(S3, f"student_base_inherit12_s{SEED}.pt")
    sh(f"{T} --data '{CUHK}/detected' --warmup_epochs 2 --epochs 25 --out '{S3}' --cache /tmp/reid_cache_c3")
    sh(f"python -m reid_pilot.v2 {base} --out '{S3}' --ckpt_extra '{c3}' --stages e10")
    if CUHKSYSU:
        import kagglehub
        CS = os.path.join(DL, "cuhksysu")
        if not os.path.isdir(os.path.join(CS, "bounding_box_train")):
            sh(f"python tools/prep_cuhksysu.py '{kagglehub.dataset_download('manaschaiaonon/cuhk-sysu')}' '{CS}'")
        sh(f"{T} --data '{CS}' --warmup_epochs 1 --epochs 8 --out '{SC}' --cache /tmp/reid_cache_cs")
        sh(f"python -m reid_pilot.v2 {base} --out '{SC}' --ckpt_extra '{c3}' "
           f"--ckpt_extra2 '{SC}/student_base_inherit12_s{SEED}.pt' --stages e11 e12")"""),
    md("## 5. Results"),
    code("""res = json.load(open(os.path.join(OUT, "v2_results.json")))
for d in [os.path.join(WORK, "results_v2_merged")] + sorted(glob.glob(os.path.join(WORK, "results_v2_inh", "inh*"))):
    p = os.path.join(d, "v2_results.json")
    if os.path.exists(p):
        for name, sets in json.load(open(p)).get("e8", {}).items():
            for tgt, rows in sets.items():
                print(f"\\n[e8] {name} -> {tgt}")
                for k, r in rows.items():
                    if k.startswith("feat"):
                        print(f"  {k:16s} mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f} cam-kNN {r['cam_knn']:5.1f}"
                              + (f" | +CCN mAP {r['mAP_ccn']:5.1f} R1 {r['R1_ccn']:5.1f}" if 'mAP_ccn' in r else ""))
for d, stage in ((os.path.join(WORK, "spec_c3"), "e10"), (os.path.join(WORK, "spec_cs"), "e11")):
    p = os.path.join(d, "v2_results.json")
    if os.path.exists(p):
        for tgt, rows in json.load(open(p)).get(stage, {}).items():
            print(f"\\n[{stage}] -> {tgt}")
            for name, r in rows.items():
                print(f"  {name:44s} mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f} cam-kNN {r['cam_knn']:5.1f}"
                      + (f" | +CCN mAP {r['mAP_ccn']:5.1f} R1 {r['R1_ccn']:5.1f}" if 'mAP_ccn' in r else ""))
p = os.path.join(WORK, "spec_cs", "v2_results.json")
if os.path.exists(p):
    for tgt, r in json.load(open(p)).get("e12", {}).items():
        print(f"\\n[e12] site-calibrated merge -> {tgt}, specialists {r['specialists']}")
        for k in ("selected", "uniform", "oracle_not_usable"):
            print(f"  {k:18s} w={r[k]['w']} mAP {r[k]['mAP']:5.1f} R1 {r[k]['R1']:5.1f} | calibration cam-kNN {r[k]['cal_cam_knn']:5.1f}")
        print("  Spearman(calibration camera bias, test mAP) over all mixes:", r["spearman_bias_vs_mAP"])
for stage in ("e5", "e6", "e7"):
    for pair, rows in res.get(stage, {}).items():
        if not isinstance(rows, dict) or pair == "update_geometry":
            continue
        print(f"\\n[{stage}] {pair}")
        for name, r in rows.items():
            print(f"  {name:34s} mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f} cam-kNN {r['cam_knn']:5.1f}"
                  + (f" | +CCN mAP {r['mAP_ccn']:5.1f} R1 {r['R1_ccn']:5.1f}" if 'mAP_ccn' in r else ""))
print("update geometry:", res.get("e7", {}).get("update_geometry"))
for stage in ("e1", "e3"):
    for pair, rows in res.get(stage, {}).items():
        print(f"\\n[{stage}] {pair}")
        for name, r in rows.items():
            print(f"  {name:34s} mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f} cam-kNN {r['cam_knn']:5.1f}"
                  + (f" | +CCN mAP {r['mAP_ccn']:5.1f} R1 {r['R1_ccn']:5.1f}" if 'mAP_ccn' in r else ""))
for mode, rows in res.get("e2", {}).items():
    print(f"\\n[e2] {mode}")
    for name, r in rows.items():
        if name != "log":
            print(f"  {name:34s} mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f} cam-kNN {r['cam_knn']:5.1f} | +CCN mAP {r['mAP_ccn']:5.1f} R1 {r['R1_ccn']:5.1f}")
print(json.dumps(res.get("e4", {}), indent=1)[:6000])
print("minutes per stage:", res.get("minutes"))"""),
    code("""import shutil
import tarfile
z = os.path.join(WORK, "pilot3_results.tgz")
with tarfile.open(z, "w:gz") as tf:                     # every result folder, without the model weights
    for d in glob.glob(os.path.join(WORK, "results_v2*")) + glob.glob(os.path.join(WORK, "spec_c*")):
        for f in glob.glob(os.path.join(d, "**", "*.json*"), recursive=True):
            tf.add(f, arcname=os.path.relpath(f, WORK))
small = os.path.join(WORK, "v2_results.json")
shutil.copy(os.path.join(OUT, "v2_results.json"), small)
print(z, small)
if ON_COLAB and not SMOKE:
    from google.colab import files
    files.download(small)"""),
]
import sys as _sys
_stages, _seed, _name = (_sys.argv[1:4] + [None] * 3)[:3] if len(_sys.argv) > 1 else ('["e5", "e6", "e7"]', "0", "reid_pilot_v3.ipynb")
for c in cells:
    c.source = c.source.replace("__STAGES__", _stages).replace("__SEED__", _seed)
nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"},
                                                 "accelerator": "GPU", "colab": {"gpuType": "T4"}})
out = os.path.join(ROOT, _name)
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
