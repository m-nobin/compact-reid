"""Task 4. Token pruning of the ADAPTED model: accuracy at 100 / 50 / 35% of the tokens, compute and CPU latency.

Reads the pruned students that reid_pilot.train --variant kdprune --kd_only wrote into --dir (student_*.pt), distilled
from the adapted model on the site's unlabelled train-split images (no labels). Read-outs on the target test split:
  q-pruned   queries at the keep ratio, gallery at all tokens (the edge device embeds the query; the gallery is
             embedded once on the server)
  both       queries and gallery at the keep ratio
each plain and calibrated (camera statistics + cross-camera cohort normalisation from the frozen 3,000 calibration
images, which are embedded at all tokens, as the gallery). Then GFLOPs and CPU latency at batch size 1, 4 threads.
"""
import argparse
import glob
import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from .data import CachedSplit, prepare_dataset
from .evaluate import evaluate
from .latency import cpu_latency, gflops
from .student import build_student


def feats(model, split, keep, dev):
    out = []
    with torch.no_grad():
        for i in range(0, len(split), 256):
            x = split.batch(slice(i, i + 256), dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                o = model(x, keep, "scorer" if keep < 1 else "none")
            out.append(F.normalize(o["feat"].float(), dim=1).cpu())
    return torch.cat(out).numpy()


def main(argv=None):
    from .v2 import SITE_TRAIN, SubSplit, ccn_from, cohort_norm_scores, evaluate_sim
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--market", default=None)
    ap.add_argument("--cuhk", default=None)
    ap.add_argument("--target", choices=("cuhk03-detected", "market"), required=True)
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--ncal", type=int, default=3000)
    ap.add_argument("--cal_seed", type=int, default=0)
    ap.add_argument("--keeps", type=float, nargs="+", default=[1.0, 0.5, 0.35])
    ap.add_argument("--latency", action="store_true")
    args = ap.parse_args(argv)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.target == "market":
        c = prepare_dataset(args.market, args.cache, "market")
    else:
        c = prepare_dataset(os.path.join(args.cuhk, "detected"), args.cache, "cuhk03d", splits=("query", "gallery"))
    q, g = CachedSplit(c["query"]), CachedSplit(c["gallery"])
    root, cname = SITE_TRAIN[args.target](args)
    train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
    cal = SubSplit(train, np.random.default_rng(args.cal_seed).choice(len(train), min(args.ncal, len(train)), replace=False))
    res = {}
    for ck in sorted(glob.glob(os.path.join(args.dir, "student_*.pt"))):
        st = torch.load(ck, map_location="cpu")
        model = build_student(st["args"]["arch"], st["num_classes"], st["args"]["layer"], teacher_dim=1280, pretrained=False,
                              scorer=st["args"]["variant"] == "kdprune")
        model.load_state_dict(st["model"])
        model = model.to(dev).eval()
        name = os.path.basename(ck)[8:-3]
        r = res.setdefault(name, {})
        g_full, c_full = feats(model, g, 1.0, dev), feats(model, cal, 1.0, dev)
        for keep in args.keeps:
            fq = feats(model, q, keep, dev)
            fg = g_full if keep == 1.0 else feats(model, g, keep, dev)
            row = {}
            for mode, gg in (("q-pruned", g_full), ("both", fg)):
                m = evaluate(fq, gg, q.pids, g.pids, q.camids, g.camids)
                q2, g2 = ccn_from(c_full, cal.camids, [fq, gg], [q.camids, g.camids])
                c2 = ccn_from(c_full, cal.camids, [c_full], [cal.camids])[0]
                mc = evaluate_sim(cohort_norm_scores(q2, g2, q.camids, g.camids, c2, cal.camids), q.pids, g.pids, q.camids, g.camids)
                row[mode] = {"mAP": round(m["mAP"], 2), "R1": round(m["R1"], 2), "mAP_cal": round(mc["mAP"], 2), "R1_cal": round(mc["R1"], 2)}
            if args.latency:
                cpu = model.to("cpu").float()
                x = torch.rand(1, 3, 256, 128)
                fn = (lambda z, k=keep: cpu(z, k, "scorer" if k < 1 else "none"))
                row["gflops"] = round(gflops(fn, x), 2)
                row["cpu_ms_bs1_4threads"] = round(float(np.atleast_1d(cpu_latency(fn, x, threads=4, warmup=5, runs=30))[0]), 1)
                model = cpu.to(dev)
            r[f"keep {keep:.2f}"] = row
            print(f"[prune-eval] {args.target} {name} keep {keep:.2f} :: " + " | ".join(
                f"{k} mAP {v['mAP']:.1f} R1 {v['R1']:.1f} cal mAP {v['mAP_cal']:.1f} R1 {v['R1_cal']:.1f}" for k, v in row.items() if isinstance(v, dict))
                + (f" | {row['gflops']} GFLOPs, CPU {row['cpu_ms_bs1_4threads']} ms" if args.latency else ""), flush=True)
            with open(os.path.join(args.dir, "prune_eval.json"), "w") as fh:
                json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
