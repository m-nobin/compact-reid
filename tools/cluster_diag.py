"""Diagnostic on the DEVELOPMENT target only (CUHK03 train split; labels read only to score the clusters):
quality of label-free clusters from the merged model, with plain and with calibrated distances."""
import sys, time
import numpy as np, torch
from sklearn.cluster import DBSCAN
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from calib_lab import cam_stats, ccn_apply

def jaccard(D, k1=30, k2=6):
    """Jaccard distance of k-reciprocal neighbour sets (Zhong et al. 2017, as used for clustering in SpCL)."""
    n = D.shape[0]
    rank = torch.argsort(D, 1)[:, :k1 + 1].numpy()
    Dn = D.numpy()
    half = int(round(k1 / 2)) + 1
    def krecip(i, k):
        f = rank[i, :k + 1]
        b = rank[f, :k + 1]
        return f[(b == i).any(1)]
    V = np.zeros((n, n), dtype=np.float32)
    for i in range(n):
        idx = krecip(i, k1)
        exp = idx
        for c in idx:
            cc = krecip(c, half - 1)
            if len(np.intersect1d(cc, idx)) > 2 / 3 * len(cc):
                exp = np.append(exp, cc)
        exp = np.unique(exp)
        w = np.exp(-Dn[i, exp])
        V[i, exp] = w / w.sum()
    if k2 > 1:
        V = np.stack([V[rank[i, :k2]].mean(0) for i in range(n)])
    Vt = torch.from_numpy(V)
    J = torch.empty(n, n)
    for i0 in range(0, n, 256):
        mn = torch.minimum(Vt[i0:i0 + 256, None, :], Vt[None, :, :]).sum(-1) if False else None
        a = Vt[i0:i0 + 256]
        # sum of minima through the non-zero columns of each row
        out = torch.zeros(a.shape[0], n)
        for r in range(a.shape[0]):
            nz = torch.nonzero(a[r])[:, 0]
            out[r] = torch.minimum(Vt[:, nz], a[r, nz][None, :]).sum(1)
        J[i0:i0 + 256] = 1 - out / (2 - out)
    return J.clamp(min=0)

def score(lab, pid, cam, name):
    n = len(lab); m = lab >= 0
    L = torch.from_numpy(lab); P = torch.from_numpy(pid)
    same_c = (L[:, None] == L[None, :]) & torch.from_numpy(m)[:, None] & torch.from_numpy(m)[None, :]
    same_c.fill_diagonal_(False)
    same_p = P[:, None] == P[None, :]; same_p.fill_diagonal_(False)
    tp = (same_c & same_p).sum().item()
    xc = torch.from_numpy(cam[:, None] != cam[None, :])
    prec, rec = tp / max(same_c.sum().item(), 1), tp / same_p.sum().item()
    xprec = (same_c & same_p & xc).sum().item() / max((same_c & xc).sum().item(), 1)
    xrec = (same_c & same_p & xc).sum().item() / (same_p & xc).sum().item()
    ncl = len(np.unique(lab[m]))
    both = np.mean([len(np.unique(cam[lab == c])) > 1 for c in np.unique(lab[m])]) if ncl else 0
    print(f"{name:44s} clusters {ncl:4d} (true ids {len(np.unique(pid))}) | clustered {m.mean()*100:5.1f}% | pairs: precision {prec*100:5.1f} recall {rec*100:5.1f} | cross-camera pairs: precision {xprec*100:5.1f} recall {xrec*100:5.1f} | clusters with both cameras {both*100:4.0f}%", flush=True)

z = np.load(sys.argv[1])
tf, tc, tp = z["tf"].astype(np.float32), z["t_cams"], z["t_pids_diagnostic_only"]
n = len(tf)
f0 = torch.from_numpy(tf); D0 = (2 - 2 * (f0 @ f0.T)).clamp(min=0)
st, glob = cam_stats(tf, tc); f1 = torch.from_numpy(ccn_apply(tf, tc, st, glob)); S1 = f1 @ f1.T
D1 = (2 - 2 * S1).clamp(min=0)
k = 10; S = S1.clone(); S.fill_diagonal_(-9)
cams = np.unique(tc); R = torch.stack([S[:, torch.from_numpy(np.nonzero(tc == c)[0])].topk(k, 1).values.mean(1) for c in cams], 1)
ci = torch.from_numpy(np.searchsorted(cams, tc)); ar = torch.arange(n)
Sn = S1 - 0.5 * (R[ar[:, None], ci[None, :]] + R[ar[None, :], ci[:, None]])
D2 = (2 - 2 * Sn).clamp(min=0); D2.fill_diagonal_(0)
for name, D in (("raw", D0), ("camera statistics", D1), ("camera statistics + cohort norm", D2)):
    t0 = time.time(); J = jaccard(D); J = torch.minimum(J, J.T).numpy().astype(np.float64); np.fill_diagonal(J, 0)
    for eps in (0.4, 0.5, 0.6):
        lab = DBSCAN(eps=eps, min_samples=4, metric="precomputed", n_jobs=-1).fit_predict(J)
        score(lab, tp, tc, f"{name}, Jaccard, eps {eps}")
    print(f"   ({time.time() - t0:.0f} s)")
