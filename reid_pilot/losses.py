"""ReID and distillation losses."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossEntropyLabelSmooth(nn.Module):
    def __init__(self, eps=0.1):
        super().__init__()
        self.eps = eps

    def forward(self, logits, target):
        logp = F.log_softmax(logits.float(), dim=1)
        n = logits.shape[1]
        y = torch.zeros_like(logp).scatter_(1, target[:, None], 1)
        y = (1 - self.eps) * y + self.eps / n
        return (-y * logp).sum(1).mean()


def triplet_hard(feat, target, margin=0.3):
    """Batch-hard triplet loss on L2-normalised features (Euclidean distance)."""
    f = F.normalize(feat.float(), dim=1)
    d = torch.cdist(f, f)
    same = target[:, None] == target[None, :]
    ap = (d * same).amax(1)
    an = d.masked_fill(same, float("inf")).amin(1)
    return F.relu(ap - an + margin).mean()


def kd_embed(student_proj, teacher_feat):
    """1 - cosine between the projected student feature and the teacher's 1280-d feature."""
    return (1 - F.cosine_similarity(student_proj.float(), teacher_feat.float(), dim=1)).mean()


def kd_relation(student_feat, teacher_feat):
    """Match in-batch cosine-similarity matrices (relational knowledge)."""
    s = F.normalize(student_feat.float(), dim=1)
    t = F.normalize(teacher_feat.float(), dim=1)
    return F.mse_loss(s @ s.T, t @ t.T)


def kd_relevance(student_scores, teacher_map, tau_t=0.05, tau_s=1.0):
    """KL(teacher || student) between per-image distributions over the 128 patches.
    teacher_map is a similarity difference (small range), hence the low teacher temperature."""
    p = F.softmax(teacher_map.float() / tau_t, dim=1)
    logq = F.log_softmax(student_scores.float() / tau_s, dim=1)
    return F.kl_div(logq, p, reduction="batchmean")


# ---------------------------------------------------------------- merge-aware local training (E13)
def triplet_camera(feat, target, cams, margin=0.3):
    """Camera-aware triplet: the farthest image of the same person from ANOTHER camera must be closer than
    the nearest image of another person from the SAME camera. Anchors without both kinds of pair are skipped."""
    f = F.normalize(feat.float(), dim=1)
    d = torch.cdist(f, f)
    same = target[:, None] == target[None, :]
    samec = cams[:, None] == cams[None, :]
    pos, neg = same & ~samec, ~same & samec
    valid = pos.any(1) & neg.any(1)
    if not valid.any():
        return d.sum() * 0.0
    ap = d.masked_fill(~pos, -1.0).amax(1)
    an = d.masked_fill(~neg, float("inf")).amin(1)
    return F.relu(ap - an + margin)[valid].mean()


class CameraNull:
    """Camera-offset nulling. For each image take the residual r = f - (mean feature of its identity in the batch);
    the mean residual of a camera is that camera's signature. A running estimate of each signature is kept, and the
    loss is the projection of the batch signature on the running direction, so only the persistent camera offset is
    pushed to zero (not the within-identity spread). Needs camera ids only; inert when a site has one camera."""

    def __init__(self, n_cam, dim, momentum=0.9):
        self.m = torch.zeros(n_cam, dim)
        self.seen = torch.zeros(n_cam, dtype=torch.bool)
        self.mom = momentum

    def __call__(self, feat, target, cams):
        f = F.normalize(feat.float(), dim=1)
        if self.m.device != f.device:
            self.m, self.seen = self.m.to(f.device), self.seen.to(f.device)
        ids, inv = torch.unique(target, return_inverse=True)
        mu = torch.zeros(len(ids), f.shape[1], device=f.device).index_add_(0, inv, f)
        mu = mu / torch.bincount(inv, minlength=len(ids)).clamp(min=1)[:, None]
        r = f - mu[inv]
        loss, norm = f.sum() * 0.0, 0.0
        for c in torch.unique(cams).tolist():
            sel = cams == c
            mc = r[sel].mean(0)
            with torch.no_grad():
                self.m[c] = mc.detach() if not self.seen[c] else self.mom * self.m[c] + (1 - self.mom) * mc.detach()
                self.seen[c] = True
                norm += float(self.m[c].norm()) * float(sel.float().mean())
            loss = loss + sel.float().mean() * (mc * F.normalize(self.m[c], dim=0)).sum()
        self.last_norm = norm  # weighted mean norm of the running camera signatures (logged)
        return loss
