"""Token selection shared by the teacher (training-free pilot) and the student (learned scorer)."""
import torch

GRID_H, GRID_W = 16, 8  # 256x128 input, 16x16 patches
N_PATCH = GRID_H * GRID_W


def num_keep(keep_ratio, n=N_PATCH):
    return max(1, int(float(keep_ratio) * int(n) + 0.5))


def select_tokens(x, scores, keep_ratio, fuse=True):
    """Keep the CLS token plus the top-k patch tokens by score.

    x:      B x (1 + N) x D, CLS first
    scores: B x N (higher = keep)
    Returns (x_new, keep_idx) where keep_idx is B x k (sorted, patch indices 0..N-1).
    If fuse, the dropped tokens are averaged (softmax-weighted by score) into one extra token,
    as in EViT, so their information is not thrown away entirely.
    """
    b, n1, d = x.shape
    n = n1 - 1
    if keep_ratio >= 1.0:
        return x, torch.arange(n, device=x.device).expand(b, n)
    k = num_keep(keep_ratio, n)
    keep_idx = scores.topk(k, dim=1).indices.sort(dim=1).values
    cls, patches = x[:, :1], x[:, 1:]
    kept = patches.gather(1, keep_idx[..., None].expand(-1, -1, d))
    out = [cls, kept]
    if fuse and k < n:
        dropped = torch.ones(b, n, device=x.device).scatter(1, keep_idx, 0.0) > 0.5  # export-friendly
        s = scores.float().masked_fill(~dropped, float("-inf"))
        w = torch.softmax(s, dim=1).to(x.dtype)  # weights over dropped tokens only
        out.append((w[..., None] * patches).sum(1, keepdim=True))
    return torch.cat(out, dim=1), keep_idx


def center_scores(b, device):
    """Centre prior: keep tokens near the middle of the crop (a trivial, data-free baseline)."""
    ys = torch.arange(GRID_H, device=device).float() - (GRID_H - 1) / 2
    xs = torch.arange(GRID_W, device=device).float() - (GRID_W - 1) / 2
    d = (ys[:, None] / GRID_H) ** 2 + (xs[None, :] / GRID_W) ** 2
    return (-d).flatten().expand(b, -1)


def random_scores(b, device, generator=None):
    return torch.rand(b, N_PATCH, device=device, generator=generator)


def keep_mask_image(keep_idx, h=256, w=128):
    """B x k patch indices -> B x 1 x h x w binary mask for visualisation."""
    b = keep_idx.shape[0]
    m = torch.zeros(b, N_PATCH, device=keep_idx.device)
    m.scatter_(1, keep_idx, 1.0)
    m = m.view(b, 1, GRID_H, GRID_W)
    return torch.nn.functional.interpolate(m, size=(h, w), mode="nearest")
