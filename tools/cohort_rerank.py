"""Cohort reciprocal encoding: re-ranking without the gallery (development target only so far).

Standard k-reciprocal re-ranking (Zhong et al., CVPR 2017) encodes every test image by its reciprocal neighbours AMONG THE
TEST IMAGES, so it needs the whole gallery and every query at once. Here every image is encoded on its own by its
reciprocal neighbours in the site's unlabelled calibration images (the cohort), separately per camera. Two images are
compared by the overlap of their codes plus the cohort-normalised first-order score. Nothing is estimated from the test
set, no identity label is used, and a code depends only on the image and the cohort, so it can be stored with the image."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_lab import l2, eval_sim, cam_stats, ccn_apply  # noqa: E402
from calib_lab2 import norm_scores  # noqa: E402


def cohort_thresholds(C, cc, k):
    """thr[n, j] = similarity of cohort image n to its k-th nearest cohort image of camera cams[j] (itself excluded)."""
    Ct = torch.from_numpy(C)
    S = Ct @ Ct.T
    S.fill_diagonal_(-2.0)
    cams = np.unique(cc)
    thr = torch.stack([S[:, torch.from_numpy(np.nonzero(cc == c)[0])].topk(k, dim=1).values[:, -1] for c in cams], 1)
    return thr, cams, S


def encode(X, xc, C, cc, thr, cams, k1=20, k2=6, Vc=None, reciprocal=True):
    """Codes of the images X over the cohort: one block per cohort camera, each block sums to 1 (or is empty).
    A cohort image n of camera c enters the code of x if n is among the k1 nearest camera-c cohort images of x and, with
    reciprocal=True, x would be among the k1 nearest camera-cam(x) images of n. Vc (codes of the cohort images themselves)
    turns on the expansion step: the code of x is averaged with the codes of its k2 nearest cohort images."""
    Xt, Ct = torch.from_numpy(X), torch.from_numpy(C)
    S = Xt @ Ct.T
    V = torch.zeros_like(S)
    pos = {int(c): j for j, c in enumerate(cams)}
    xcol = torch.as_tensor([pos.get(int(c), 0) for c in xc])
    for j, c in enumerate(cams):
        cols = torch.from_numpy(np.nonzero(cc == c)[0])
        top = S[:, cols].topk(min(k1, len(cols)), dim=1)
        keep = torch.ones_like(top.values, dtype=torch.bool)
        if reciprocal:
            keep = top.values >= thr[cols][top.indices, xcol[:, None].expand_as(top.indices)]
            keep[:, 0] = True                                           # the nearest one always stays
        w = torch.exp(-(2 - 2 * top.values).clamp(min=0)) * keep
        w = w / w.sum(1, keepdim=True)
        V[torch.arange(len(X))[:, None], cols[top.indices]] = w
    if Vc is not None and k2 > 1:
        nb = S.topk(k2, dim=1).indices
        V = (V + Vc[nb].sum(1)) / (k2 + 1)
    return V


def code_overlap(Vq, Vg):
    """Jaccard-style overlap of two code sets: sum of minima / (sum of maxima)."""
    out = torch.empty(len(Vq), len(Vg))
    tot_g = Vg.sum(1)
    for i in range(len(Vq)):
        nz = torch.nonzero(Vq[i]).squeeze(1)
        m = torch.minimum(Vq[i, nz][None, :], Vg[:, nz]).sum(1)
        out[i] = m / (Vq[i].sum() + tot_g - m).clamp(min=1e-12)
    return out


def cohort_rerank_scores(q, g, qc, gc, C, cc, k1=20, k2=6, lam=0.3, reciprocal=True, expand=True, first="norm"):
    thr, cams, _ = cohort_thresholds(C, cc, k1)
    Vc = encode(C, cc, C, cc, thr, cams, k1, 1, None, reciprocal) if expand else None
    if Vc is not None:                                                    # a cohort image is not its own neighbour
        Vc = Vc.clone()
    Vq = encode(q, qc, C, cc, thr, cams, k1, k2, Vc, reciprocal)
    Vg = encode(g, gc, C, cc, thr, cams, k1, k2, Vc, reciprocal)
    J = code_overlap(Vq, Vg)
    s1 = norm_scores(q, g, qc, gc, C, cc, 10, 1.0, "cross") if first == "norm" else torch.from_numpy(q) @ torch.from_numpy(g).T
    lo, hi = s1.min(), s1.max()
    return (1 - lam) * J + lam * (s1 - lo) / (hi - lo), J


def run(path, n=3000, draw=0, grid=False):
    z = np.load(path)
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    idx = np.random.default_rng(draw).choice(len(tf), min(n, len(tf)), replace=False)
    cf, cc = tf[idx], tc[idx]
    st, glob = cam_stats(cf, cc)
    q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
    ev = lambda s: eval_sim(s, qp, gp, qc, gc)
    rows = {"camera statistics": ev(torch.from_numpy(q1) @ torch.from_numpy(g1).T),
            "+ cohort normalisation": ev(norm_scores(q1, g1, qc, gc, c1, cc, 10, 1.0, "cross"))}
    s, J = cohort_rerank_scores(q1, g1, qc, gc, c1, cc)
    rows["+ cohort reciprocal encoding (k1=20, k2=6, lam=0.3)"] = ev(s)
    rows["  codes alone (lam=0)"] = ev(J)
    if grid:
        rows["  no reciprocity test"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, reciprocal=False)[0])
        rows["  no expansion step"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, expand=False)[0])
        rows["  first-order term = plain cosine"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, first="cos")[0])
        for k1 in (10, 30, 50):
            rows[f"  k1={k1}"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, k1=k1)[0])
        for k2 in (1, 3, 10):
            rows[f"  k2={k2}"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, k2=k2)[0])
        for lam in (0.1, 0.5, 0.7):
            rows[f"  lam={lam}"] = ev(cohort_rerank_scores(q1, g1, qc, gc, c1, cc, lam=lam)[0])
    print("==", os.path.basename(path), f"| {len(cf)} cohort images, draw {draw}")
    for k, v in rows.items():
        print(f"    {k:56s} {v[0]:5.1f} / {v[1]:5.1f}")
    return rows


if __name__ == "__main__":
    grid = "--grid" in sys.argv
    for p in [a for a in sys.argv[1:] if not a.startswith("--")]:
        run(p, grid=grid)
