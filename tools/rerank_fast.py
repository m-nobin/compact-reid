"""k-reciprocal re-ranking (Zhong et al., CVPR 2017) with neighbour lists and sparse vectors, so that Market-1501
(19,281 test images) fits in a few GB of memory. The distance is 2 - 2 * similarity for unit features, or the
cross-camera cohort-normalised score turned into a distance. Reference only: re-ranking uses the whole gallery."""
import numpy as np
import torch


def _rows(F, R, cams, i0, i1):
    """Distances of rows i0:i1 to all images. R (n x C) holds r(x, c); None = plain cosine distance."""
    s = F[i0:i1] @ F.T
    if R is None:
        return (2 - 2 * s).clamp(min=0)
    a = R[i0:i1][:, cams]                 # r(x_i, camera of x_j)
    b = R[:, cams[i0:i1]].T               # r(x_j, camera of x_i)
    return (2 - 2 * (s - 0.5 * (a + b))).clamp(min=0)   # the same form as the cosine distance, on the normalised score


def rerank_fast(F, nq, R=None, cams=None, k1=20, k2=6, lam=0.3, chunk=1024):
    F = torch.as_tensor(F)
    n = F.shape[0]
    if R is not None:
        R, cams = torch.as_tensor(R), torch.as_tensor(np.asarray(cams))
        off = None
    K = k1 + 1
    nb = torch.empty(n, K, dtype=torch.long)
    nd = torch.empty(n, K)
    rmax = torch.empty(n)
    dq = torch.empty(nq, n)
    for i0 in range(0, n, chunk):
        d = _rows(F, R, cams, i0, min(i0 + chunk, n))
        if R is not None:
            idx = torch.arange(i0, min(i0 + chunk, n))
            d[torch.arange(len(idx)), idx] = 0.0                      # an image is at distance 0 from itself
        rmax[i0:i0 + chunk] = d.max(1).values
        d = d / rmax[i0:i0 + chunk, None]                              # the original divides by the column maximum; the matrix is symmetric
        t = d.topk(K, dim=1, largest=False)
        nb[i0:i0 + chunk], nd[i0:i0 + chunk] = t.indices, t.values
        if i0 < nq:
            dq[i0:min(i0 + chunk, nq)] = d[:max(0, min(i0 + chunk, nq) - i0)]
    nbn = nb.numpy()
    half = int(round(k1 / 2)) + 1
    sets = [set(r.tolist()) for r in nbn]
    hsets = [set(r[:half].tolist()) for r in nbn]
    import scipy.sparse as sp
    rows, cols, vals = [], [], []
    for i in range(n):
        fi = [j for j in nbn[i] if i in sets[j]]
        exp = set(fi)
        for c in fi:
            ci = [j for j in nbn[c, :half] if c in hsets[j]]
            if len(set(ci) & set(fi)) > 2 / 3 * len(ci):
                exp |= set(ci)
        exp = np.fromiter(exp, dtype=np.int64)
        # distances from i to the members of its set (members outside its own top list need a direct value)
        pos = {j: p for p, j in enumerate(nbn[i])}
        dv = np.empty(len(exp), dtype=np.float32)
        miss = [t for t, j in enumerate(exp) if j not in pos]
        for t, j in enumerate(exp):
            if j in pos:
                dv[t] = nd[i, pos[j]]
        if miss:
            mj = torch.as_tensor(exp[miss])
            s = F[i] @ F[mj].T
            if R is None:
                dd = (2 - 2 * s).clamp(min=0)
            else:
                dd = (2 - 2 * (s - 0.5 * (R[i, cams[mj]] + R[mj, cams[i]]))).clamp(min=0)
            dv[miss] = (dd / rmax[i]).numpy()
        w = np.exp(-dv)
        rows.append(np.full(len(exp), i)); cols.append(exp); vals.append(w / w.sum())
    V = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n), dtype=np.float32)
    if k2 > 1:
        A = sp.csr_matrix((np.full(n * k2, 1.0 / k2, dtype=np.float32), (np.repeat(np.arange(n), k2), nbn[:, :k2].reshape(-1))), shape=(n, n))
        V = (A @ V).tocsr()
    Vc = V.tocsc()
    out = np.empty((nq, n - nq), dtype=np.float32)
    for i in range(nq):
        r = V.getrow(i)
        mins = np.zeros(n, dtype=np.float32)
        for k, v in zip(r.indices, r.data):
            col = Vc.getcol(k)
            mins[col.indices] += np.minimum(v, col.data)
        jac = 1 - mins / (2 - mins)
        out[i] = -((1 - lam) * jac[nq:] + lam * dq[i, nq:].numpy())
    return torch.from_numpy(out)
