"""Offline work on site calibration, from features dumped by `v2.py --stages mix --mix_dump` (development target only).

What a calibration method may use: the features and camera ids of n unlabelled train-split images of the site (the
calibration images, "cohort"), and each test image's own feature and camera id. No statistic is taken over the test
set, no identity label is used. Identity labels are read only to report mAP and Rank-1.

Usage: python tools/calib_lab.py <features.npz> [...] [--n 3000] [--draws 0 1 2] [--grid]
"""
import argparse
import sys

import numpy as np
import torch


def l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


def eval_sim(sim, q_pids, g_pids, q_cams, g_cams):
    """mAP and Rank-1 from a query x gallery similarity matrix (Market-1501 protocol: same id AND same camera ignored)."""
    sim = torch.as_tensor(sim, dtype=torch.float32)
    qp, gp, qc, gc = (torch.as_tensor(np.asarray(x)) for x in (q_pids, g_pids, q_cams, g_cams))
    aps, r1 = [], []
    for s in range(0, sim.shape[0], 512):
        sm = sim[s:s + 512].clone()
        same = gp[None, :] == qp[s:s + 512, None]
        junk = same & (gc[None, :] == qc[s:s + 512, None])
        sm[junk] = -1e9
        order = sm.argsort(dim=1, descending=True)
        rel = (same & ~junk).gather(1, order).float()
        nrel = rel.sum(1)
        ok = nrel > 0
        prec = rel.cumsum(1) / torch.arange(1, rel.shape[1] + 1)[None, :]
        aps.append(((prec * rel).sum(1) / nrel.clamp(min=1))[ok])
        r1.append(rel[:, 0][ok])
    return round(float(torch.cat(aps).mean()) * 100, 2), round(float(torch.cat(r1).mean()) * 100, 2)


# ------------------------------------------------------------------ feature-level calibration
def cam_stats(cf, cc):
    gm, gs = cf.mean(0), cf.std(0) + 1e-6
    st = {int(c): (cf[cc == c].mean(0), cf[cc == c].std(0) + 1e-6) for c in np.unique(cc)}
    return st, (gm, gs)


def ccn_apply(f, c, st, glob, scale=True):
    out = np.empty_like(f)
    for cam in np.unique(c):
        m, sd = st.get(int(cam), glob)
        out[c == cam] = (f[c == cam] - m) / (sd if scale else 1.0)
    return l2(out)


def mutual_pairs(cf, cc, r=1):
    """Cross-camera reciprocal pairs among the calibration images: j is i's nearest other-camera image and i is among
    the r nearest other-camera images of j. Returns (i, j) index arrays (each unordered pair once)."""
    f = torch.from_numpy(cf)
    c = torch.from_numpy(np.asarray(cc))
    sim = (f @ f.T).masked_fill(c[:, None] == c[None, :], -2.0)
    top = sim.topk(r, dim=1).indices
    nn1 = top[:, 0]
    back = top[nn1]
    ok = (back == torch.arange(len(f))[:, None]).any(1)
    i = torch.nonzero(ok).squeeze(1)
    j = nn1[i]
    keep = i < j if r == 1 else torch.ones_like(i, dtype=torch.bool)
    return i[keep].numpy(), j[keep].numpy()


def wccn_matrix(cf, pairs, alpha=0.5, power=0.5):
    """Within-pair covariance of reciprocal cross-camera pairs, shrunk towards the identity; returns the matrix that
    whitens it (S ** -power). alpha = 1 is the identity (no change)."""
    d = cf[pairs[0]] - cf[pairs[1]]
    S = (d.T @ d) / max(len(d), 1)
    D = S.shape[0]
    S = (1 - alpha) * S + alpha * (np.trace(S) / D) * np.eye(D, dtype=S.dtype)
    w, V = np.linalg.eigh(S.astype(np.float64))
    return ((V * np.clip(w, 1e-10, None) ** (-power)) @ V.T).astype(np.float32)


def whiten_matrix(cf, alpha=0.5, power=0.5):
    """Whitening with the covariance of all calibration features, shrunk towards the identity (alpha = 1: no change)."""
    x = cf - cf.mean(0)
    S = (x.T @ x) / len(x)
    D = S.shape[0]
    S = (1 - alpha) * S + alpha * (np.trace(S) / D) * np.eye(D, dtype=S.dtype)
    w, V = np.linalg.eigh(S.astype(np.float64))
    return ((V * np.clip(w, 1e-10, None) ** (-power)) @ V.T).astype(np.float32)


def nap_matrix(cf, pairs, k=16):
    """Nuisance projection: remove the k directions along which reciprocal cross-camera pairs differ most."""
    d = cf[pairs[0]] - cf[pairs[1]]
    _, _, Vt = np.linalg.svd(d, full_matrices=False)
    V = Vt[:k].T
    return (np.eye(cf.shape[1], dtype=np.float32) - V @ V.T).astype(np.float32)


def cohort_smooth(f, c, cf, cc, k=5, beta=0.5, other_only=True, tau=0.05):
    """Move each feature towards its k nearest calibration images seen by OTHER cameras (softmax-weighted mean)."""
    ft, cft = torch.from_numpy(f), torch.from_numpy(cf)
    sim = ft @ cft.T
    if other_only:
        sim = sim.masked_fill(torch.from_numpy(np.asarray(c))[:, None] == torch.from_numpy(np.asarray(cc))[None, :], -2.0)
    top = sim.topk(k, dim=1)
    w = torch.softmax(top.values / tau, dim=1)
    nb = (cft[top.indices] * w[..., None]).sum(1)
    return l2((ft + beta * nb).numpy())


# ------------------------------------------------------------------ score-level calibration
def cohort_means(f, cf, cc, k=10):
    """For every image and every camera: mean similarity to its k nearest calibration images of that camera
    (and the std of those similarities). Returns ({cam: mean}, {cam: std}) with arrays of length len(f)."""
    ft, cft = torch.from_numpy(f), torch.from_numpy(cf)
    sim = ft @ cft.T
    mu, sd = {}, {}
    for cam in np.unique(cc):
        cols = torch.from_numpy(np.nonzero(cc == cam)[0])
        top = sim[:, cols].topk(min(k, len(cols)), dim=1).values
        mu[int(cam)], sd[int(cam)] = top.mean(1).numpy(), top.std(1).numpy() + 1e-6
    return mu, sd


def cam_csls(qf, gf, qc, gc, cf, cc, k=10, lam=1.0, mode="csls"):
    """Camera-aware cohort score normalisation.
      csls   s'(q, g) = s - lam/2 * [ r_cam(g)(q) + r_cam(q)(g) ],  r_c(x) = mean similarity of x to its k nearest
             calibration images of camera c: how 'hub-like' x is towards that camera
      asnorm s'(q, g) = 1/2 * [ (s - mu_cam(g)(q)) / sd_cam(g)(q) + (s - mu_cam(q)(g)) / sd_cam(q)(g) ]
    A camera of the test set that has no calibration image falls back to all calibration images."""
    s = torch.from_numpy(qf) @ torch.from_numpy(gf).T
    mq, sq = cohort_means(qf, cf, cc, k)
    mg, sg = cohort_means(gf, cf, cc, k)
    allq, allsq = cohort_means(qf, cf, np.zeros_like(cc), k)
    allg, allsg = cohort_means(gf, cf, np.zeros_like(cc), k)
    rq, rg = torch.empty_like(s), torch.empty_like(s)       # rq[i, j] = r_{cam(g_j)}(q_i);  rg[i, j] = r_{cam(q_i)}(g_j)
    vq, vg = torch.empty_like(s), torch.empty_like(s)
    for cam in np.unique(gc):
        cols = torch.from_numpy(np.nonzero(gc == cam)[0])
        rq[:, cols] = torch.from_numpy(mq.get(int(cam), allq[0]))[:, None]
        vq[:, cols] = torch.from_numpy(sq.get(int(cam), allsq[0]))[:, None]
    for cam in np.unique(qc):
        rows = torch.from_numpy(np.nonzero(qc == cam)[0])
        rg[rows, :] = torch.from_numpy(mg.get(int(cam), allg[0]))[None, :]
        vg[rows, :] = torch.from_numpy(sg.get(int(cam), allsg[0]))[None, :]
    if mode == "csls":
        return s - 0.5 * lam * (rq + rg)
    return 0.5 * ((s - rq) / vq + (s - rg) / vg)


# ------------------------------------------------------------------ the lab
def run(path, n, draw, grid):
    z = np.load(path)
    qf, gf, tf = (z[k].astype(np.float32) for k in ("qf", "gf", "tf"))
    qp, gp, qc, gc, tc = z["q_pids"], z["g_pids"], z["q_cams"], z["g_cams"], z["t_cams"]
    idx = np.random.default_rng(draw).choice(len(tf), min(n, len(tf)), replace=False)
    cf, cc = tf[idx], tc[idx]
    ev = lambda sim: eval_sim(sim, qp, gp, qc, gc)
    cos = lambda a, b: torch.from_numpy(a) @ torch.from_numpy(b).T
    rows = {}
    rows["raw"] = ev(cos(qf, gf))
    st, glob = cam_stats(cf, cc)
    q1, g1, c1 = (ccn_apply(x, c, st, glob) for x, c in ((qf, qc), (gf, gc), (cf, cc)))
    rows["camera stats (calibration)"] = ev(cos(q1, g1))
    # transductive reference (statistics of the test set), not a calibration method
    allf, allc = np.concatenate([qf, gf]), np.concatenate([qc, gc])
    stt, globt = cam_stats(allf, allc)
    rows["camera stats (test set, reference)"] = ev(cos(ccn_apply(qf, qc, stt, globt), ccn_apply(gf, gc, stt, globt)))
    pr = mutual_pairs(c1, cc, r=1)
    purity = float((z["t_pids_diagnostic_only"][idx][pr[0]] == z["t_pids_diagnostic_only"][idx][pr[1]]).mean()) if len(pr[0]) else 0.0
    print(f"  [{path.split('/')[-1]} draw {draw}] {len(cf)} calibration images, {len(np.unique(cc))} cameras, "
          f"{len(pr[0])} reciprocal cross-camera pairs (diagnostic only: {100 * purity:.0f}% are the same person)")
    alphas = (0.1, 0.3, 0.5, 0.7, 0.9) if grid else (0.5,)
    for a in alphas:
        W = wccn_matrix(c1, pr, alpha=a)
        rows[f"+ pair whitening a={a}"] = ev(cos(l2(q1 @ W), l2(g1 @ W)))
    for a in ((0.1, 0.5, 0.9) if grid else (0.5,)):
        W = whiten_matrix(c1, alpha=a)
        rows[f"+ global whitening a={a}"] = ev(cos(l2(q1 @ W), l2(g1 @ W)))
    for k in ((4, 16, 64) if grid else (16,)):
        P = nap_matrix(c1, pr, k=k)
        rows[f"+ nuisance projection k={k}"] = ev(cos(l2(q1 @ P), l2(g1 @ P)))
    for k in ((5, 10, 20, 50, 200) if grid else (10,)):
        for lam in ((0.5, 1.0) if grid else (1.0,)):
            rows[f"+ camera-aware CSLS k={k} lam={lam}"] = ev(cam_csls(q1, g1, qc, gc, c1, cc, k=k, lam=lam))
        rows[f"+ camera-aware AS-norm k={max(k, 20)}"] = ev(cam_csls(q1, g1, qc, gc, c1, cc, k=max(k, 20), mode="asnorm"))
    rows["raw + camera-aware CSLS k=10 (no camera stats)"] = ev(cam_csls(qf, gf, qc, gc, cf, cc, k=10))
    for k, b in (((3, 0.3), (5, 0.5), (10, 0.5), (5, 1.0)) if grid else ((5, 0.5),)):
        q2, g2 = cohort_smooth(q1, qc, c1, cc, k, b), cohort_smooth(g1, gc, c1, cc, k, b)
        rows[f"+ cohort smoothing k={k} beta={b}"] = ev(cos(q2, g2))
    W = wccn_matrix(c1, pr, alpha=0.5)
    q3, g3, c3 = l2(q1 @ W), l2(g1 @ W), l2(c1 @ W)
    rows["+ pair whitening a=0.5 + camera-aware CSLS k=10"] = ev(cam_csls(q3, g3, qc, gc, c3, cc, k=10))
    for name, (m, r) in rows.items():
        print(f"    {name:52s} mAP {m:5.1f}  R1 {r:5.1f}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--n", type=int, default=3000)
    ap.add_argument("--draws", type=int, nargs="+", default=[0])
    ap.add_argument("--grid", action="store_true")
    a = ap.parse_args()
    for p in a.files:
        acc = {}
        for d in a.draws:
            for k, v in run(p, a.n, d, a.grid).items():
                acc.setdefault(k, []).append(v)
        if len(a.draws) > 1:
            print(f"  mean over {len(a.draws)} draws of the calibration images:")
            for k, v in acc.items():
                v = np.array(v)
                print(f"    {k:52s} mAP {v[:, 0].mean():5.2f} +- {v[:, 0].std():.2f}  R1 {v[:, 1].mean():5.2f} +- {v[:, 1].std():.2f}")
