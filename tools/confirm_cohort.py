"""ONE run of the frozen site calibration on saved features (written to the proposal before the features were opened):
camera statistics from 3,000 unlabelled calibration images (draw 0), then cross-camera cohort normalisation with
10 neighbours and weight 1. Reported next to it: raw scores, the cohort without camera ids, five draws.

Usage: python tools/confirm_cohort.py <features.npz> [...]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_lab import eval_sim, cam_stats, ccn_apply  # noqa: E402
from calib_lab2 import norm_scores, cohort_r  # noqa: E402
from rerank_fast import rerank_fast  # noqa: E402

K, LAM, NCAL = 10, 1.0, 3000


def one(z, draw):
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    idx = np.random.default_rng(draw).choice(len(tf), min(NCAL, len(tf)), replace=False)
    cf, cc = tf[idx], tc[idx]
    ev = lambda s: eval_sim(s, qp, gp, qc, gc)
    st, glob = cam_stats(cf, cc)
    q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
    cos = lambda a, b: torch.from_numpy(a) @ torch.from_numpy(b).T
    extra = {}
    if draw == 0:   # with standard re-ranking, which uses the whole gallery (reference regime)
        allf, allc = np.concatenate([q1, g1]), np.concatenate([qc, gc])
        r = cohort_r(allf, c1, cc, K)
        cams_sorted = sorted(k for k in r if k != "any")
        R = torch.stack([r[c] for c in cams_sorted] + [r["any"]], 1)           # last column: fallback for a camera without calibration images
        ci = np.array([cams_sorted.index(int(c)) if int(c) in cams_sorted else len(cams_sorted) for c in allc])
        extra = {"camera statistics + re-ranking": ev(rerank_fast(allf, len(q1))),
                 "camera statistics + cohort normalisation + re-ranking": ev(rerank_fast(allf, len(q1), R=R, cams=ci))}
    return {"raw": ev(cos(qf, gf)), **extra,
            "camera statistics": ev(cos(q1, g1)),
            "camera statistics + cohort normalisation (frozen)": ev(norm_scores(q1, g1, qc, gc, c1, cc, K, LAM, "cross")),
            "camera statistics + cohort without camera ids": ev(norm_scores(q1, g1, qc, gc, c1, cc, K, LAM, "any")),
            "raw + cohort normalisation": ev(norm_scores(qf, gf, qc, gc, cf, cc, K, LAM, "cross"))}, len(np.unique(cc)), len(np.unique(np.concatenate([qc, gc])))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        z = np.load(p)
        acc = {}
        for d in range(5):
            rows, ncal_cam, ntest_cam = one(z, d)
            for k, v in rows.items():
                acc.setdefault(k, []).append(v)
        print(f"== {os.path.basename(p)} | query {len(z['q_pids'])}, gallery {len(z['g_pids'])}, train-split pool {len(z['t_cams'])} | cameras: {ncal_cam} in the cohort, {ntest_cam} in the test set")
        for k, v in acc.items():
            v = np.array(v)
            more = f" | 5 draws: {v[:, 0].mean():5.2f} +- {v[:, 0].std():.2f} / {v[:, 1].mean():5.2f} +- {v[:, 1].std():.2f}" if len(v) > 1 else ""
            print(f"    {k:54s} draw 0: {v[0, 0]:5.1f} / {v[0, 1]:5.1f}{more}")
        d0 = acc["camera statistics + cohort normalisation (frozen)"][0][0] - acc["camera statistics"][0][0]
        print(f"    gain of the frozen method over camera statistics, draw 0: {d0:+.2f} mAP  ->  {'PASS' if d0 >= 2.0 else 'FAIL'} (bar +2.0)")
