"""Feature extraction and standard ReID evaluation (mAP, CMC) with the Market-1501 protocol."""
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def extract(fn, split, device, batch=256, amp=True):
    """fn(x in [0,1]) -> B x D features. Returns L2-normalised float32 numpy array."""
    feats = []
    for s in range(0, len(split), batch):
        x = split.batch(slice(s, s + batch), device)
        with torch.autocast(device_type=device.type if hasattr(device, "type") else "cuda",
                            dtype=torch.float16, enabled=amp and str(device).startswith("cuda")):
            f = fn(x)
        feats.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(feats).numpy()


def evaluate(qf, gf, q_pids, g_pids, q_cams, g_cams, max_rank=50):
    """Cosine distance; gallery images with the same pid AND camera as the query are ignored."""
    q = torch.from_numpy(qf)
    g = torch.from_numpy(gf)
    dist = (1 - q @ g.T).numpy()
    num_q, num_g = dist.shape
    max_rank = min(max_rank, num_g)
    indices = np.argsort(dist, axis=1)
    matches = (g_pids[indices] == q_pids[:, None]).astype(np.int32)
    all_cmc, all_ap, valid = [], [], 0
    for i in range(num_q):
        order = indices[i]
        remove = (g_pids[order] == q_pids[i]) & (g_cams[order] == q_cams[i])
        keep = ~remove
        raw = matches[i][keep]
        if not raw.any():
            continue
        cmc = raw.cumsum()
        cmc[cmc > 1] = 1
        all_cmc.append(cmc[:max_rank] if len(cmc) >= max_rank else np.pad(cmc, (0, max_rank - len(cmc)), constant_values=1))
        valid += 1
        n_rel = raw.sum()
        tmp = raw.cumsum() / (np.arange(len(raw)) + 1.0)
        all_ap.append((tmp * raw).sum() / n_rel)
    if valid == 0:
        raise RuntimeError("No query has a valid match in the gallery")
    cmc = np.asarray(all_cmc, dtype=np.float32).mean(0)
    return {"mAP": float(np.mean(all_ap)) * 100, "R1": float(cmc[0]) * 100, "R5": float(cmc[min(4, max_rank - 1)]) * 100,
            "R10": float(cmc[min(9, max_rank - 1)]) * 100}


def run_eval(q_fn, g_fn, query, gallery, device, batch=256, gallery_feats=None):
    """Extract (or reuse) features and evaluate. Returns (metrics, qf, gf)."""
    qf = extract(q_fn, query, device, batch)
    gf = gallery_feats if gallery_feats is not None else extract(g_fn, gallery, device, batch)
    m = evaluate(qf, gf, query.pids, gallery.pids, query.camids, gallery.camids)
    return m, qf, gf
