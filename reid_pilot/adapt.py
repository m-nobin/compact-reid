"""E21. Label-free site adaptation, step 1: pseudo-identities for the unlabelled images of a new site.

Features of the site's unlabelled train-split images from the current model
  -> site calibration (camera statistics, then cross-camera cohort normalisation with the set itself as the cohort,
     an image's own entry left out)
  -> Jaccard distance of k-reciprocal neighbour sets (Zhong et al., CVPR 2017, as used for clustering in SpCL)
  -> DBSCAN.
The identity labels of the site are never used to make the pseudo-identities. With --diag they are read only to print
the quality of the clusters (development target only). Step 2 is reid_pilot.train --pseudo <this file> --init_vit <model>.

Example:
  python -m reid_pilot.adapt --model merged/full3.pt --data /data/cuhk03-np/detected --cache /tmp/c --name market --out labels_r1.npz
"""
import argparse
import time

import numpy as np
import torch

from .data import CachedSplit, make_synthetic_market, prepare_dataset
from .evaluate import extract


def calibrated_distance(f, cams, k=10, mode="full"):
    """Pairwise distance inside one unlabelled set. mode 'none': 2 - 2 cos. 'cam': after camera statistics.
    'full': camera statistics, then s'(i, j) = s(i, j) - 1/2 [r(i, cam j) + r(j, cam i)], r(x, c) = mean similarity of x
    to its k nearest images of camera c in the set (x itself left out)."""
    from .v2 import ccn_from
    cams = np.asarray(cams)
    if mode != "none":
        f = ccn_from(f, cams, [f], [cams])[0]
    F_ = torch.from_numpy(np.ascontiguousarray(f)).float()
    S = F_ @ F_.T
    if mode == "full":
        n = len(F_)
        S0 = S.clone()
        S0.fill_diagonal_(-9.0)
        cs = np.unique(cams)
        R = torch.stack([S0[:, torch.from_numpy(np.nonzero(cams == c)[0])].topk(min(k, int((cams == c).sum()) - 1), 1).values.mean(1) for c in cs], 1)
        ci = torch.from_numpy(np.searchsorted(cs, cams))
        ar = torch.arange(n)
        S = S - 0.5 * (R[ar[:, None], ci[None, :]] + R[ar[None, :], ci[:, None]])
    D = (2 - 2 * S).clamp(min=0)
    D.fill_diagonal_(0.0)
    return D


def jaccard_distance(D, k1=30, k2=6):
    """Jaccard distance of k-reciprocal neighbour sets, dense, for one set of n images (n x n float32)."""
    n = D.shape[0]
    k1 = min(k1, n - 1)
    rank = torch.argsort(D, 1)[:, :k1 + 1].numpy()
    Dn = D.numpy()
    half = int(round(k1 / 2))

    def krecip(i, k):
        f = rank[i, :k + 1]
        return f[(rank[f, :k + 1] == i).any(1)]

    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        idx = krecip(i, k1)
        exp = idx
        for c in idx:
            cc = krecip(c, half)
            if len(np.intersect1d(cc, idx)) > 2 / 3 * len(cc):
                exp = np.append(exp, cc)
        exp = np.unique(exp)
        w = np.exp(-Dn[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V)
    J = torch.empty(n, n)
    for i in range(n):
        nz = torch.nonzero(Vt[i])[:, 0]
        mn = torch.minimum(Vt[:, nz], Vt[i, nz][None, :]).sum(1)
        J[i] = 1 - mn / (2 - mn)
    J = torch.minimum(J, J.T).clamp(min=0)
    J.fill_diagonal_(0.0)
    return J


def ca_jaccard_distance(D, cams, k1=30, k2=6, k1_intra=5, k1_inter=20, k2_intra=2, k2_inter=4):
    """CA-Jaccard distance (Chen et al., CVPR 2024), CKRNNs + CLQE, re-implemented after the official code
    (github.com/chen960/CA-Jaccard, caj/utils/caj_rerank.py, MIT licence). D: n x n distance (2 - 2 cos).
    The defaults are the authors' Market-1501 setting (k1_intra 5, k1_inter 20, k2_intra 2, k2_inter 4)."""
    Dn = D.numpy().astype(np.float32)
    n = Dn.shape[0]
    cams = np.asarray(cams)
    cam_mask = cams[:, None] == cams[None, :]
    inter_rank = np.argsort(Dn + 999.0 * cam_mask, axis=1)[:, :k1_inter + 2]
    intra_rank = np.argsort(Dn + 999.0 * (~cam_mask), axis=1)[:, :k1_intra + 2]

    def krecip(rank, i, k):
        f = rank[i, :k + 1]
        b = rank[f, :k + 1]
        return f[np.where(b == i)[0]]

    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        idx = np.unique(np.union1d(krecip(intra_rank, i, k1_intra), krecip(inter_rank, i, k1_inter)))
        d = Dn[i, idx]
        w = np.exp(-(d - d.min()))
        V[i, idx] = w / w.sum()
    if k2 != 1:
        V = np.stack([V[np.append(intra_rank[i, :k2_intra], inter_rank[i, :k2_inter])].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V)
    J = torch.empty(n, n)
    for i in range(n):
        nz = torch.nonzero(Vt[i])[:, 0]
        mn = torch.minimum(Vt[:, nz], Vt[i, nz][None, :]).sum(1)
        J[i] = 1 - mn / (2 - mn)
    J = J.clamp(min=0)
    J.fill_diagonal_(0.0)
    return J


def cluster_quality(lab, pid, cam):
    """Diagnostic only (needs identity labels): pair precision / recall of the clusters, all pairs and cross-camera pairs."""
    m = torch.from_numpy(lab >= 0)
    L, P, C = torch.from_numpy(lab), torch.from_numpy(np.asarray(pid)), torch.from_numpy(np.asarray(cam))
    same_c = (L[:, None] == L[None, :]) & m[:, None] & m[None, :]
    same_c.fill_diagonal_(False)
    same_p = P[:, None] == P[None, :]
    same_p.fill_diagonal_(False)
    xc = C[:, None] != C[None, :]
    tp, txp = (same_c & same_p).sum().item(), (same_c & same_p & xc).sum().item()
    return {"precision": tp / max(same_c.sum().item(), 1), "recall": tp / max(same_p.sum().item(), 1),
            "x_precision": txp / max((same_c & xc).sum().item(), 1), "x_recall": txp / max((same_p & xc).sum().item(), 1)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None, help="the current model: a merged encoder saved by v2 --mix_save, or a model saved by reid_pilot.train")
    ap.add_argument("--data", default=None, help="root of the new site (Market-1501 layout)")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--name", default="market", help="cache name of the site (the same as reid_pilot.train uses: market)")
    ap.add_argument("--n", type=int, default=0, help="number of unlabelled train-split images (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calib", choices=("full", "cam", "none"), default="full")
    ap.add_argument("--k", type=int, default=10, help="neighbours of the cohort normalisation")
    ap.add_argument("--k1", type=int, default=30)
    ap.add_argument("--k2", type=int, default=6)
    ap.add_argument("--eps", type=float, default=0.5)
    ap.add_argument("--min_samples", type=int, default=4)
    ap.add_argument("--dist", choices=("jaccard", "cajaccard"), default="jaccard", help="cajaccard: camera-aware Jaccard (CVPR 2024), the baseline of task 2a")
    ap.add_argument("--out", required=True)
    ap.add_argument("--diag", action="store_true", help="print cluster quality from the identity labels (development target only)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    from sklearn.cluster import DBSCAN
    from .v2 import SubSplit, load_any, load_specialist

    dev = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        import os
        args.data = args.data or make_synthetic_market(os.path.join(args.cache, "synthetic"))
        args.k1, args.min_samples = 6, 2
    m = load_specialist(None, dev, allow_random=True) if (args.smoke and not args.model) else load_any(args.model, dev)
    train = CachedSplit(prepare_dataset(args.data, args.cache, args.name, splits=("train",))["train"])
    idx = np.sort(np.random.default_rng(args.seed).choice(len(train), args.n, replace=False)) if 0 < args.n < len(train) else np.arange(len(train))
    sub = SubSplit(train, idx)
    t0 = time.time()
    with torch.no_grad():
        f = extract(lambda z: m(z)["feat"], sub, dev)
    cams = np.asarray(train.camids)[idx]
    D = calibrated_distance(f, cams, args.k, args.calib)
    J = (ca_jaccard_distance(D, cams, args.k1, args.k2) if args.dist == "cajaccard" else jaccard_distance(D, args.k1, args.k2)).numpy().astype(np.float64)
    lab = DBSCAN(eps=args.eps, min_samples=args.min_samples, metric="precomputed", n_jobs=-1).fit_predict(J)
    ncl, used = int(lab.max()) + 1, float((lab >= 0).mean())
    both = float(np.mean([len(np.unique(cams[lab == c])) > 1 for c in range(ncl)])) if ncl else 0.0
    msg = f"[adapt] {len(idx)} unlabelled images, {len(np.unique(cams))} cameras, calibration {args.calib}, distance {args.dist}, eps {args.eps}: {ncl} clusters, {used * 100:.1f}% of images clustered, {both * 100:.0f}% of clusters span cameras, {time.time() - t0:.0f} s"
    if args.diag:
        q = cluster_quality(lab, np.asarray(train.pids)[idx], cams)
        msg += (f" | DIAGNOSTIC (labels read for this line only): true identities {len(np.unique(np.asarray(train.pids)[idx]))}, pair precision {q['precision'] * 100:.1f} recall {q['recall'] * 100:.1f}, "
                f"cross-camera precision {q['x_precision'] * 100:.1f} recall {q['x_recall'] * 100:.1f}")
    print(msg, flush=True)
    np.savez(args.out, idx=idx, labels=lab.astype(np.int64))


if __name__ == "__main__":
    main()
