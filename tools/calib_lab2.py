"""Ablations of the camera-aware cohort score normalisation on dumped development features (see calib_lab.py)."""
import argparse
import sys
import os

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_lab import l2, eval_sim, cam_stats, ccn_apply  # noqa: E402


def topk_mean(sim, k):
    return sim.topk(min(k, sim.shape[1]), dim=1).values.mean(1)


def cohort_r(f, cf, cc, k):
    """r[c][i] = mean similarity of image i to its k nearest cohort images of camera c; r['any'] ignores the camera."""
    sim = torch.from_numpy(f) @ torch.from_numpy(cf).T
    r = {"any": topk_mean(sim, k)}
    for cam in np.unique(cc):
        r[int(cam)] = topk_mean(sim[:, torch.from_numpy(np.nonzero(cc == cam)[0])], k)
    return r


def norm_scores(qf, gf, qc, gc, cf, cc, k=10, lam=1.0, mode="cross", terms="both"):
    """s' = s - lam/2 * (a(q, g) + b(q, g)).
      cross  a = r_{cam(g)}(q), b = r_{cam(q)}(g)      each image against the cohort of the OTHER image's camera
      same   a = r_{cam(q)}(q), b = r_{cam(g)}(g)      each image against the cohort of its OWN camera
      any    a = r(q), b = r(g)                         cohort without camera ids (plain CSLS with a cohort)
      test   a = mean top-k similarity of q to the gallery, b = of g to the queries (plain CSLS on the test set, reference)"""
    s = torch.from_numpy(qf) @ torch.from_numpy(gf).T
    if mode == "test":
        a = topk_mean(s, k)[:, None].expand_as(s)
        b = topk_mean(s.T, k)[None, :].expand_as(s)
    else:
        rq, rg = cohort_r(qf, cf, cc, k), cohort_r(gf, cf, cc, k)
        a, b = torch.empty_like(s), torch.empty_like(s)
        if mode == "any":
            a[:], b[:] = rq["any"][:, None], rg["any"][None, :]
        elif mode == "same":
            for cam in np.unique(qc):
                a[torch.from_numpy(np.nonzero(qc == cam)[0])] = rq.get(int(cam), rq["any"])[qc == cam][:, None]
            for cam in np.unique(gc):
                b[:, torch.from_numpy(np.nonzero(gc == cam)[0])] = rg.get(int(cam), rg["any"])[gc == cam][None, :]
        else:
            for cam in np.unique(gc):
                a[:, torch.from_numpy(np.nonzero(gc == cam)[0])] = rq.get(int(cam), rq["any"])[:, None]
            for cam in np.unique(qc):
                b[torch.from_numpy(np.nonzero(qc == cam)[0])] = rg.get(int(cam), rg["any"])[None, :]
    if terms == "query":
        b = torch.zeros_like(b)
    if terms == "gallery":
        a = torch.zeros_like(a)
    return s - 0.5 * lam * (a + b)


def rerank(qf, gf, k1=20, k2=6, lam=0.3):
    """k-reciprocal re-ranking (Zhong et al., CVPR 2017) on the test set. Reference only: it uses the whole gallery."""
    f = torch.from_numpy(np.concatenate([qf, gf]))
    nq, n = len(qf), len(qf) + len(gf)
    dist = (2 - 2 * f @ f.T).clamp(min=0)
    dist = (dist / dist.max(0, keepdim=True).values).T.contiguous()
    rank = dist.argsort(dim=1)
    V = torch.zeros_like(dist)
    for i in range(n):
        fwd = rank[i, :k1 + 1]
        bwd = rank[fwd, :k1 + 1]
        fi = fwd[(bwd == i).any(1)]
        exp = fi
        for c in fi.tolist():
            cf_ = rank[c, :int(round(k1 / 2)) + 1]
            cb = rank[cf_, :int(round(k1 / 2)) + 1]
            ci = cf_[(cb == c).any(1)]
            if len(np.intersect1d(ci.numpy(), fi.numpy())) > 2 / 3 * len(ci):
                exp = torch.cat([exp, ci])
        exp = torch.unique(exp)
        w = torch.exp(-dist[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = torch.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    jac = torch.zeros(nq, n)
    Vt = V.T.contiguous()
    for i in range(nq):
        nz = torch.nonzero(V[i]).squeeze(1)
        mins = torch.minimum(V[i, nz][None, :], V[:, nz]).sum(1)
        jac[i] = 1 - mins / (2 - mins)
    final = jac * (1 - lam) + dist[:nq] * lam
    return -final[:, nq:]


def run(path, n, draw, full):
    z = np.load(path)
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    idx = np.random.default_rng(draw).choice(len(tf), min(n, len(tf)), replace=False)
    cf, cc = tf[idx], tc[idx]
    ev = lambda sim: eval_sim(sim, qp, gp, qc, gc)
    cos = lambda a, b: torch.from_numpy(a) @ torch.from_numpy(b).T
    st, glob = cam_stats(cf, cc)
    q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
    rows = {"raw": ev(cos(qf, gf)), "camera stats": ev(cos(q1, g1))}
    A = (qc, gc)
    for mode in ("cross", "any", "same", "test"):
        rows[f"raw + norm[{mode}] k=10"] = ev(norm_scores(qf, gf, *A, cf, cc, 10, 1.0, mode))
        rows[f"camera stats + norm[{mode}] k=10"] = ev(norm_scores(q1, g1, *A, c1, cc, 10, 1.0, mode))
    if full:
        for t in ("query", "gallery"):
            rows[f"camera stats + norm[cross] k=10, {t} term only"] = ev(norm_scores(q1, g1, *A, c1, cc, 10, 1.0, "cross", t))
        for lam in (0.5, 1.5, 2.0):
            rows[f"camera stats + norm[cross] k=10 lam={lam}"] = ev(norm_scores(q1, g1, *A, c1, cc, 10, lam))
        for k in (1, 3, 5, 20, 50):
            rows[f"camera stats + norm[cross] k={k}"] = ev(norm_scores(q1, g1, *A, c1, cc, k))
        rows["re-ranking (test set, reference)"] = ev(rerank(qf, gf))
        rows["camera stats + re-ranking (test set, reference)"] = ev(rerank(q1, g1))
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, nargs="+", default=[3000])
    ap.add_argument("--draws", type=int, nargs="+", default=[0])
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    for p in a.files:
        for n in a.n:
            acc = {}
            for d in a.draws:
                for k, v in run(p, n, d, a.full and d == a.draws[0]).items():
                    acc.setdefault(k, []).append(v)
            print(f"== {os.path.basename(p)} | {n} calibration images | {len(a.draws)} draw(s)")
            for k, v in acc.items():
                v = np.array(v)
                sd = f" +- {v[:, 0].std():.2f}" if len(v) > 1 else ""
                print(f"    {k:56s} mAP {v[:, 0].mean():5.1f}{sd}  R1 {v[:, 1].mean():5.1f}")
