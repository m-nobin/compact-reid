"""Development target only (CUHK03): cameras treated as languages. Unlabelled site images of camera a and camera b are
aligned the way bilingual lexicon induction aligns two word spaces: reciprocal cross-camera pairs under the cohort-
normalised score act as the dictionary, a linear map is solved in closed form, and the two steps are repeated.
No identity label, no test-set statistic. Identity labels are read only to report mAP / Rank-1 and pair purity."""
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from calib_lab import l2, eval_sim, cam_stats, ccn_apply  # noqa: E402
from calib_lab2 import norm_scores  # noqa: E402


def csls_pairs(fa, fb, k=10, r=1):
    """Reciprocal pairs between two sets under CSLS computed inside the cohort. Returns index arrays (ia, ib)."""
    A, B = torch.from_numpy(fa), torch.from_numpy(fb)
    s = A @ B.T
    ra = s.topk(min(k, s.shape[1]), dim=1).values.mean(1)
    rb = s.topk(min(k, s.shape[0]), dim=0).values.mean(0)
    c = 2 * s - ra[:, None] - rb[None, :]
    nb = c.argmax(1)
    back = c.topk(r, dim=0).indices          # r best a for each b
    ia = torch.arange(len(A))
    ok = (back[:, nb] == ia[None, :]).any(0)
    return ia[ok].numpy(), nb[ok].numpy()


def procrustes(X, Y, lam):
    """Orthogonal W minimising ||X W^T - Y|| with a pull towards the identity (lam = weight of the identity)."""
    M = Y.T @ X / len(X) + lam * np.eye(X.shape[1], dtype=np.float32) * (np.trace(Y.T @ X) / len(X) / X.shape[1])
    U, _, Vt = np.linalg.svd(M.astype(np.float64), full_matrices=False)
    return (U @ Vt).astype(np.float32)


def ridge_map(X, Y, lam):
    """Linear W with X W^T ~ Y, shrunk towards the identity: W = I + (Y - X)^T X (X^T X + lam n I)^-1."""
    n, d = X.shape
    G = X.T @ X + lam * n * np.eye(d, dtype=np.float32) * (np.trace(X.T @ X) / n / d)
    return (np.eye(d, dtype=np.float32) + np.linalg.solve(G.astype(np.float64), (X.T @ (Y - X)).astype(np.float64)).T).astype(np.float32)


def run(path, kind="procrustes", lams=(1.0,), iters=(1, 3), n=3000, draw=0, verbose=True):
    z = np.load(path)
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    tp = z["t_pids_diagnostic_only"]
    idx = np.random.default_rng(draw).choice(len(tf), min(n, len(tf)), replace=False)
    cf, cc, cp = tf[idx], tc[idx], tp[idx]
    st, glob = cam_stats(cf, cc)
    q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
    ev = lambda s: eval_sim(s, qp, gp, qc, gc)
    out = {"camera statistics": ev(torch.from_numpy(q1) @ torch.from_numpy(g1).T),
           "+ cohort normalisation": ev(norm_scores(q1, g1, qc, gc, c1, cc, 10, 1.0, "cross"))}
    cams = np.unique(cc)
    assert len(cams) == 2, "this lab is for a two-camera site"
    a, b = cams
    for lam in lams:
        Q, G, C = q1.copy(), g1.copy(), c1.copy()
        for it in range(1, max(iters) + 1):
            ia, ib = csls_pairs(C[cc == a], C[cc == b])
            X, Y = C[cc == a][ia], C[cc == b][ib]
            pur = float((cp[cc == a][ia] == cp[cc == b][ib]).mean())
            W = procrustes(X, Y, lam) if kind == "procrustes" else ridge_map(X, Y, lam)
            for F, cam in ((Q, qc), (G, gc), (C, cc)):          # camera a is mapped onto camera b
                F[cam == a] = l2(F[cam == a] @ W.T)
            if it in iters:
                out[f"{kind} lam={lam} it={it} ({len(ia)} pairs, {100 * pur:.0f}% same person) + cohort normalisation"] = ev(norm_scores(Q, G, qc, gc, C, cc, 10, 1.0, "cross"))
                out[f"{kind} lam={lam} it={it}, cosine only"] = ev(torch.from_numpy(Q) @ torch.from_numpy(G).T)
    if verbose:
        print("==", os.path.basename(path))
        for k, v in out.items():
            print(f"    {k:86s} {v[0]:5.1f} / {v[1]:5.1f}")
    return out


if __name__ == "__main__":
    kind = sys.argv[1]
    lams = [float(x) for x in sys.argv[2].split(",")]
    for p in sys.argv[3:]:
        run(p, kind, lams)
