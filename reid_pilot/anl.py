"""Task 3. Why does a one-shot average of separately trained site models work on an unseen site?

Stage 'anl' of reid_pilot.v2. Input: ONE merge given as --mix "name=a+b+c" (the three site models of one seed).
For every target in --mix_targets that has a train split, and with the same frozen calibration as everywhere else
(3,000 unlabelled train-split images, camera statistics, cross-camera cohort normalisation), it measures:

  A  weight-space statistics per block (no images): pairwise cosine of the site updates (task vectors), share of
     entries where all sites agree in sign, update norms.
  B  linear paths between every pair of site models, alpha in 0, .25, .5, .75, 1: is there a loss barrier on the
     unseen site, or a basin whose middle is better than both ends?
  C  sign-consensus split of the three-site update: agreed part alone, conflicting part alone, both (the merge).
  D  depth ablation: the merge with one group of four blocks put back to CLIP (theta0): where does the shared
     knowledge sit?
  E  camera bias: cam-kNN of every model's gallery features (printed by report()).

Identity labels of the target are read only to score mAP / Rank-1 on its test split, as in every other stage.
"""
import json
import os
import re

import numpy as np
import torch

from .data import CachedSplit, prepare_dataset
from .evaluate import evaluate, extract
from .teacher import ClipReIDTeacher

_BLK = re.compile(r"transformer\.resblocks\.(\d+)\.")


def _group(k):
    m = _BLK.match(k)
    if m:
        return f"block{int(m.group(1)):02d}"
    if k in ("ln_post.weight", "ln_post.bias", "proj"):
        return "head"
    return "embed"


def weight_stats(models, theta0):
    sd0, sds = theta0.state_dict(), [m.state_dict() for m in models]
    acc = {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            continue
        taus = torch.stack([sd[k].float().cpu() - t0.float().cpu() for sd in sds]).reshape(len(sds), -1)
        g = acc.setdefault(_group(k), {"n": 0, "agree": 0.0, "dots": torch.zeros(len(sds), len(sds))})
        sg = torch.sign(taus)
        g["agree"] += float(((sg == sg[0]).all(0) & (taus != 0).all(0)).sum())
        g["n"] += taus.shape[1]
        g["dots"] += taus @ taus.T
    out = {}
    tot = {"n": 0, "agree": 0.0, "dots": torch.zeros(len(sds), len(sds))}
    for name in sorted(acc):
        g = acc[name]
        for kk in tot:
            tot[kk] = tot[kk] + g[kk]
        out[name] = _summ(g)
    out["ALL"] = _summ(tot)
    return out


def _summ(g):
    d = g["dots"]
    nrm = d.diag().clamp(min=1e-30).sqrt()
    cos = d / (nrm[:, None] * nrm[None, :])
    k = d.shape[0]
    pairs = [round(float(cos[i, j]), 4) for i in range(k) for j in range(i + 1, k)]
    return {"n": g["n"], "sign_agree_all": round(g["agree"] / max(g["n"], 1), 4), "cos_pairs": pairs,
            "norms": [round(float(x), 3) for x in nrm]}


def _sd_combine(theta0, parts):
    """parts: list of (weight, state_dict). Returns a model with sum_i w_i * sd_i (entries mean/std from theta0)."""
    sd0, out = theta0.state_dict(), {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = parts[0][1][k].clone()
            continue
        out[k] = sum(w * sd[k].float() for w, sd in parts)
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def consensus_parts(models, theta0, beta_agree, beta_conflict):
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        taus = torch.stack([sd[k].float() - t0.float() for sd in sds])
        sg = torch.sign(taus)
        agree = (sg == sg[0]).all(0).float()
        mean = taus.mean(0)
        out[k] = t0.float() + beta_agree * agree * mean + beta_conflict * (1 - agree) * mean
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def merge_with_reset(models, theta0, reset_blocks):
    """The plain average, but blocks in reset_blocks keep theta0 (their update is dropped)."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        mm = _BLK.match(k)
        if mm and int(mm.group(1)) in reset_blocks:
            out[k] = t0.float()
        else:
            out[k] = t0.float() + torch.stack([sd[k].float() - t0.float() for sd in sds]).mean(0)
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def stage_anl(ctx, res):
    from .v2 import SITE_TRAIN, SubSplit, ccn_from, cohort_norm_scores, evaluate_sim, load_any, report
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("anl", {})
    g0 = ctx["G"]()
    spec = args.mix[0]
    name, rhs = spec.split("=", 1)
    toks = rhs.split("+")
    models = [ctx["S_ms"]() if t == "ms" else ctx["S_ma"]() if t == "ma" else load_any(t, dev) for t in toks]
    labels = [os.path.basename(os.path.dirname(t)) if "/" in t else t for t in toks]
    print(f"[anl] {name}: {labels}", flush=True)

    out["weights"] = ws = weight_stats(models, g0)
    print("[anl] A weight space (cos pairs = " + ", ".join(f"{labels[i]}~{labels[j]}" for i in range(len(toks)) for j in range(i + 1, len(toks))) + ")", flush=True)
    for gname, s in ws.items():
        print(f"  A {gname:8s} sign-agree(all) {s['sign_agree_all']:.3f} | cos {s['cos_pairs']} | norms {s['norms']}", flush=True)

    cands = {}
    for i, lab in enumerate(labels):
        cands[f"site {lab}"] = (lambda i=i: models[i])
    cands["merge (plain average)"] = lambda: consensus_parts(models, g0, 1.0, 1.0)
    cands["agreed part only"] = lambda: consensus_parts(models, g0, 1.0, 0.0)
    cands["conflicting part only"] = lambda: consensus_parts(models, g0, 0.0, 1.0)
    for grp in ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11)):
        cands[f"merge, blocks {grp[0]}-{grp[-1]} reset to CLIP"] = (lambda grp=grp: merge_with_reset(models, g0, set(grp)))
    sds = [m.state_dict() for m in models]
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            for a in (0.25, 0.5, 0.75):
                cands[f"path {labels[i]}->{labels[j]} a={a}"] = (lambda i=i, j=j, a=a: _sd_combine(g0, [(1 - a, sds[i]), (a, sds[j])]))

    for tgt, (q, g) in ctx["sets"].items():
        if tgt not in SITE_TRAIN or (args.mix_targets and tgt not in args.mix_targets):
            continue
        root, cname = SITE_TRAIN[tgt](args)
        train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
        cal = SubSplit(train, np.random.default_rng(args.e12_cal_seed).choice(len(train), min(args.e12_ncal, len(train)), replace=False))
        store = out.setdefault(tgt, {})
        for cname_, make in cands.items():
            m = make()
            fq, fg, fc = (extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g, cal))
            report(cname_, fq, fg, q, g, dev, store, with_ccn=False)
            q2, g2 = ccn_from(fc, cal.camids, [fq, fg], [q.camids, g.camids])
            c2 = ccn_from(fc, cal.camids, [fc], [cal.camids])[0]
            r = evaluate_sim(cohort_norm_scores(q2, g2, q.camids, g.camids, c2, cal.camids), q.pids, g.pids, q.camids, g.camids)
            store[cname_]["mAP_cal"], store[cname_]["R1_cal"] = round(r["mAP"], 2), round(r["R1"], 2)
            print(f"    {cname_:40s} calibrated mAP {r['mAP']:5.1f} R1 {r['R1']:5.1f}", flush=True)
            if not any(m is x for x in models):
                del m
            torch.cuda.empty_cache()
            with open(os.path.join(args.out, "anl_partial.json"), "w") as fh:   # checkpoint after every model
                json.dump(res["anl"], fh, indent=1, default=float)
