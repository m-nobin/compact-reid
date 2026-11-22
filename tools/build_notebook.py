"""Build the self-contained Kaggle notebook: every source file is embedded as a %%writefile cell."""
import os

import nbformat as nbf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SOURCES = ["reid_pilot/__init__.py", "reid_pilot/data.py", "reid_pilot/prune.py", "reid_pilot/teacher.py",
           "reid_pilot/student.py", "reid_pilot/losses.py", "reid_pilot/evaluate.py", "reid_pilot/latency.py",
           "reid_pilot/pilot.py", "reid_pilot/train.py", "reid_pilot/bench.py", "reid_pilot/report.py",
           "reid_pilot/export_demo.py", "demo/core.py", "demo/app.py", "demo/cli.py"]

md, code = nbf.v4.new_markdown_cell, nbf.v4.new_code_cell
cells = [md("""# Pilot: language-grounded token pruning distillation for edge person ReID

This notebook runs the first iteration of the proposed method end to end on **Market-1501**:

1. **Training-free pilot.** Prune the CLIP-ReID teacher's own tokens by language relevance, attention, random and other criteria, and probe where identity information sits in the image.
2. **First iteration of the method.** Train small ViT students: no teacher, + distillation, + distillation with language-guided token pruning (ours), + distillation with random pruning (control).
3. **Benchmark.** Accuracy, parameters, GFLOPs and measured CPU latency, next to published state-of-the-art results.
4. **Demo bundle.** A zip you download and run on a laptop CPU (`python demo/app.py`).

**Before you run** (Kaggle sidebar):
- *Settings*: Accelerator **GPU T4 x2**, Internet **on**.
- *Add Input*: a Market-1501 dataset (search "market-1501"). Optional: CUHK03-NP or MSMT17 in Market/MSMT format for the cross-domain test.
- If the teacher download from Google Drive fails, download `ViT-CLIP-ReID` for Market from the [CLIP-ReID README](https://github.com/Syliz517/CLIP-ReID) yourself, upload the `.pth` as a private Kaggle dataset and add it as input. The notebook finds it.

**On Colab** (no Kaggle phone verification needed): *Runtime > Change runtime type > T4 GPU*, then *Runtime > Run all*. The notebook downloads Market-1501 and the teacher itself, trains for 30 epochs on one GPU (about 3 h in total), and downloads `results.zip` and `demo_bundle.zip` to your computer at the end. Keep the tab open while it runs.

**Time** on 2 x T4: pilot about 20-30 min; four students at 60 epochs about 2 h (two at a time); benchmark and export about 15 min. Use *Save Version > Save & Run All* to run it in the background."""),
    code("""import os, sys, glob, json, time, subprocess

SMOKE = os.environ.get("REID_SMOKE", "0") == "1"   # leave as is on Kaggle (False)
EPOCHS = 60            # 60 epochs for the real run; 30 for a quick first look
ARCH = "vit_small"     # "vit_small" (22M params) or "vit_tiny" (5.7M params)
RUN_TRAINING = True
RUN_DEMO_IN_NOTEBOOK = False   # True to launch the web demo here with a public link (blocks the cell)
TEACHER_DRIVE_ID = "1GnyAVeNOg3Yug1KBBWMKKbT2x43O5Ch7"   # ViT-CLIP-ReID trained on Market-1501 (CLIP-ReID README)

EPOCHS_COLAB = 30      # free Colab has one T4 and limited session time, so its default run is shorter

ON_KAGGLE = os.path.exists("/kaggle/working")
ON_COLAB = "google.colab" in sys.modules
WORK = "/kaggle/working" if ON_KAGGLE else ("/content/work" if ON_COLAB else os.path.abspath("work"))
INPUT = "/kaggle/input" if ON_KAGGLE else ("/content/input" if ON_COLAB else os.path.abspath("input"))
PLATFORM = "Kaggle" if ON_KAGGLE else ("Colab" if ON_COLAB else "Local")
CODE = os.path.join(WORK, "reid-pilot")
RESULTS = os.path.join(WORK, "results")
CACHE = "/tmp/reid_cache"            # decoded image caches (kept out of the 20 GB output folder)
CKPT_DIR = "/tmp/reid_ckpt"
for d in (CODE, RESULTS, CACHE, CKPT_DIR):
    os.makedirs(d, exist_ok=True)
os.makedirs(INPUT, exist_ok=True)
if ON_COLAB and not SMOKE:
    EPOCHS = min(EPOCHS, EPOCHS_COLAB)
if SMOKE:
    EPOCHS, ARCH = 2, "vit_tiny"
os.chdir(CODE)
print("platform:", PLATFORM, "| work dir:", CODE, "| epochs:", EPOCHS, "| arch:", ARCH, "| smoke test:", SMOKE)"""),
    md("## 1. Code\nThe cells below write the project's source files. They are the same files as in the downloadable zip.")]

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
    md("## 2. Setup: libraries, dataset and teacher checkpoint"),
    code("""def sh(cmd, log=None):
    \"\"\"Run a command, stream its output here, raise if it fails.\"\"\"
    print("$", cmd)
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = open(log, "a") if log else None
    for line in p.stdout:
        if "Warning" in line or "warn(" in line:
            continue
        print(line, end="")
        if out: out.write(line)
    p.wait()
    if p.returncode != 0:
        raise RuntimeError(f"command failed ({p.returncode}): {cmd}")

for mod, pkg in [("gdown", "gdown"), ("timm", "timm"), ("kagglehub", "kagglehub"), ("onnx", "onnx"), ("onnxruntime", "onnxruntime")]:
    try:
        __import__(mod)
    except ImportError:
        sh(f"pip install -q {pkg}")
import torch, timm
print("torch", torch.__version__, "| timm", timm.__version__, "| GPUs:", torch.cuda.device_count())
if not SMOKE and not torch.cuda.is_available():
    raise RuntimeError("No GPU. Kaggle: Session options > Accelerator > GPU T4 x2. "
                       "Colab: Runtime > Change runtime type > T4 GPU. Then run all cells again.")
SMOKE_FLAG = " --smoke" if SMOKE else \"\""""),
    code("""def find_market(base, exclude=()):
    for root, dirs, _ in os.walk(base):
        if {"bounding_box_train", "bounding_box_test", "query"} <= set(dirs) and not any(e in root for e in exclude):
            return root
    return None

def download_market():
    # outside Kaggle: fetch the public Market-1501 copy from Kaggle (no account needed), else the authors' Drive link
    dst = os.path.join(INPUT, "market-1501")
    try:
        import kagglehub
        src = kagglehub.dataset_download("pengcw1/market-1501")
        if not os.path.exists(dst):
            os.symlink(src, dst)
        return
    except Exception as e:
        print("kagglehub download failed:", type(e).__name__, str(e)[:200], "| trying the authors' Google Drive link")
    import gdown, zipfile
    z = os.path.join(INPUT, "Market-1501-v15.09.15.zip")
    gdown.download("https://drive.google.com/file/d/0B8-rUzbwVRk0c054eEozWG9COHM/view?usp=sharing"
                   "&resourcekey=0-8nyl7K9_x37HlQm34MmrYQ", z, quiet=False, fuzzy=True)
    zipfile.ZipFile(z).extractall(dst)

if SMOKE:
    sys.path.insert(0, CODE)
    from reid_pilot.data import make_synthetic_market
    MARKET = make_synthetic_market(os.path.join(INPUT, "synthetic"))
else:
    if not find_market(INPUT) and not ON_KAGGLE:
        download_market()
    MARKET = next((r for r in [find_market(os.path.join(INPUT, d)) for d in sorted(os.listdir(INPUT))]
                   if r and "market" in r.lower()), None) or find_market(INPUT)
assert MARKET, "Add a Market-1501 dataset as input (folders bounding_box_train, bounding_box_test, query)"
print("Market-1501:", MARKET)

# optional cross-domain test set: another Market-format dataset (e.g. CUHK03-NP) or MSMT17 list format
XDOMAIN, XFMT, XNAME = None, "market", None
if not SMOKE:
    for d in sorted(os.listdir(INPUT)):
        r = find_market(os.path.join(INPUT, d))
        if r and r != MARKET:
            XDOMAIN, XNAME = r, "cuhk03" if "cuhk" in r.lower() else "xdomain"
            break
        for root, _, files in os.walk(os.path.join(INPUT, d)):
            if "list_query.txt" in files and "list_gallery.txt" in files:
                XDOMAIN, XFMT, XNAME = root, "msmt17", "msmt17"
                break
        if XDOMAIN:
            break
print("Cross-domain test set:", XDOMAIN or "none (optional)")"""),
    code("""def find_teacher():
    for p in glob.glob(os.path.join(INPUT, "**", "*.pth"), recursive=True):
        if "vit" in os.path.basename(p).lower() or "clip" in p.lower():
            return p
    return None

CKPT = os.path.join(CKPT_DIR, "ViT-B-16_market.pth")
if SMOKE:
    from reid_pilot.teacher import ClipReIDTeacher
    t = ClipReIDTeacher()
    torch.save({"image_encoder." + k: v for k, v in t.state_dict().items() if k not in ("mean", "std")}, CKPT)
elif find_teacher():
    CKPT = find_teacher()
elif not os.path.exists(CKPT):
    import gdown
    gdown.download(id=TEACHER_DRIVE_ID, output=CKPT, quiet=False)
sys.path.insert(0, CODE)
from reid_pilot.teacher import ClipReIDTeacher
ClipReIDTeacher.from_checkpoint(CKPT)   # fails loudly if the file is not a CLIP-ReID ViT-B/16 checkpoint
print("teacher checkpoint:", CKPT)"""),
    md("""## 3. Training-free pilot

The teacher prunes its own tokens before block 4, using six different rules, and we measure mAP at 70, 50, 35 and 25% of the tokens. The gallery is indexed once with all tokens; only queries are pruned.

**What to look for:** does language relevance (red line) lose less mAP than attention and random? Does it rank patches like the identity-information probe does (Spearman)? If a cross-domain set is attached, does pruning hurt less, or even help, off-domain?"""),
    code("""cmd = (f"python -m reid_pilot.pilot --data '{MARKET}' --ckpt '{CKPT}' --out '{RESULTS}' --cache '{CACHE}'"
       + (f" --xdomain '{XDOMAIN}' --xdomain_fmt {XFMT} --xdomain_name {XNAME}" if XDOMAIN else "") + SMOKE_FLAG)
sh(cmd, log=os.path.join(RESULTS, "pilot.log"))
from IPython.display import Image, display
for f in sorted(glob.glob(os.path.join(RESULTS, "pilot_*.png"))):
    print(os.path.basename(f)); display(Image(f))"""),
    md("""## 4. First iteration of the method: train four students

| Run | What it adds | Question it answers |
| --- | --- | --- |
| `base` | ID + triplet loss | What a small ViT gets alone |
| `kd` | + embedding and relational distillation | How much the teacher helps |
| `kdprune` | + scorer distilled from the language relevance map, elastic keep ratio | **Ours**: faster at small accuracy cost? |
| `randprune` | same, but random tokens | Does the language criterion matter? |

With two GPUs, two runs train at the same time. The most important pair (`kdprune`, `kd`) runs first."""),
    code("""def run_parallel(variants):
    gpus = max(1, torch.cuda.device_count())
    queue = list(variants)
    while queue:
        batch, queue = queue[:gpus], queue[gpus:]
        procs = []
        for g, v in enumerate(batch):
            log = os.path.join(RESULTS, f"train_{v}_{ARCH}.out")
            cmd = (f"python -m reid_pilot.train --variant {v} --arch {ARCH} --epochs {EPOCHS} --gpu {g} "
                   f"--data '{MARKET}' --ckpt '{CKPT}' --out '{RESULTS}' --cache '{CACHE}'" + SMOKE_FLAG)
            procs.append((v, log, subprocess.Popen(cmd + f" > '{log}' 2>&1", shell=True)))
            print("started", v, "on GPU", g, "->", log)
        while any(p.poll() is None for _, _, p in procs):
            time.sleep(10 if SMOKE else 120)
            for v, log, p in procs:
                lines = [l for l in open(log).read().splitlines() if l.startswith("[train") or l.startswith("  keep")]
                print(f"[{time.strftime('%H:%M')}] {v}: {lines[-1] if lines else 'starting'}")
        for v, log, p in procs:
            if p.returncode != 0:
                print(open(log).read()[-3000:])
                raise RuntimeError(f"{v} failed, see {log}")

if RUN_TRAINING:
    # prepare the image cache once, before two processes would race to build it
    sys.path.insert(0, CODE)
    from reid_pilot.data import prepare_dataset
    prepare_dataset(MARKET, CACHE, "market")
    run_parallel(["kdprune", "kd", "base", "randprune"])"""),
    md("## 5. Benchmark: CPU latency (batch 1) and ONNX export"),
    code("""sh(f"python -m reid_pilot.bench --results '{RESULTS}' --ckpt '{CKPT}' --threads 4 --onnx --device_name '{PLATFORM} CPU'"
   + (" --runs 5" if SMOKE else ""), log=os.path.join(RESULTS, "bench.log"))"""),
    md("## 6. Results: comparison with published state of the art"),
    code("""sh(f"python -m reid_pilot.report --results '{RESULTS}' > /dev/null")
from IPython.display import Markdown, display, Image
text = open(os.path.join(RESULTS, "report.md")).read()
display(Markdown("\\n".join(l for l in text.splitlines() if not l.startswith("!["))))
for f in ["report_accuracy_vs_latency.png"] + [os.path.basename(p) for p in sorted(glob.glob(os.path.join(RESULTS, "pilot_*.png")))]:
    p = os.path.join(RESULTS, f)
    if os.path.exists(p):
        display(Image(p))"""),
    md("""## 7. Demo bundle for the presentation

Creates `demo_bundle.zip` in the output folder (about 300 MB with the teacher). Download it, unzip it next to the code, and on your laptop run:

```
pip install torch timm gradio matplotlib
python demo/app.py --bundle demo_bundle          # web demo at http://127.0.0.1:7860
python demo/cli.py --bundle demo_bundle --sweep  # terminal demo
```"""),
    code("""sh(f"python -m reid_pilot.export_demo --results '{RESULTS}' --data '{MARKET}' --cache '{CACHE}' --ckpt '{CKPT}' "
   f"--out '{WORK}/demo_bundle' --zip" + SMOKE_FLAG)
import shutil
shutil.make_archive(os.path.join(WORK, "reid-pilot-code"), "zip", CODE, ".")
shutil.make_archive(os.path.join(WORK, "results"), "zip", RESULTS, ".")
print(sorted(os.listdir(WORK)))
if ON_COLAB and not SMOKE:   # Colab files vanish when the session ends: download them now
    from google.colab import files
    for f in ("results.zip", "demo_bundle.zip"):
        files.download(os.path.join(WORK, f))"""),
    code("""# Optional: run the web demo inside the notebook with a public link (stop the cell to end it).
if RUN_DEMO_IN_NOTEBOOK:
    sh("pip install -q gradio")
    sh(f"python demo/app.py --bundle '{WORK}/demo_bundle' --share")"""),
]

nb = nbf.v4.new_notebook()
nb["cells"] = cells
nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                  "language_info": {"name": "python"}}
out = os.path.join(ROOT, "reid_pilot_kaggle.ipynb")
nbf.write(nb, out)
print("wrote", out, len(cells), "cells")
