"""Sensitivity of the frozen site calibration to the number of unlabelled calibration images (analysis, nothing is
selected from it): camera statistics + cross-camera cohort normalisation (k = 10, weight 1), 5 random draws per size.

Usage: python tools/cohort_size.py <features.npz> [...]"""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_lab import eval_sim, cam_stats, ccn_apply  # noqa: E402
from calib_lab2 import norm_scores  # noqa: E402

K, LAM = 10, 1.0
SIZES = (50, 100, 200, 500, 1000, 3000, 0)   # 0 = the whole train split

for p in sys.argv[1:]:
    z = np.load(p)
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    ev = lambda s: eval_sim(s, qp, gp, qc, gc)
    cos = lambda a, b: torch.from_numpy(a) @ torch.from_numpy(b).T
    raw = ev(cos(qf, gf))
    print(f"== {os.path.basename(p)} | raw {raw[0]:.1f} / {raw[1]:.1f} | train-split pool {len(tf)}, {len(np.unique(tc))} cameras")
    print("   images | per camera | camera statistics | + cohort normalisation   (mAP / Rank-1, mean of 5 draws, +- std of mAP)")
    for n in SIZES:
        rows = []
        for d in range(5 if n else 1):
            idx = np.random.default_rng(100 + d).choice(len(tf), n, replace=False) if n else np.arange(len(tf))
            cf, cc = tf[idx], tc[idx]
            st, glob = cam_stats(cf, cc)
            q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
            a, b = ev(cos(q1, g1)), ev(norm_scores(q1, g1, qc, gc, c1, cc, K, LAM, "cross"))
            rows.append((a[0], a[1], b[0], b[1]))
        r = np.array(rows)
        m, s = r.mean(0), r.std(0)
        print(f"   {n or len(tf):6d} | {(n or len(tf)) / len(np.unique(tc)):8.0f}   | {m[0]:5.1f} / {m[1]:5.1f} +- {s[0]:.2f} | {m[2]:5.1f} / {m[3]:5.1f} +- {s[2]:.2f}", flush=True)
