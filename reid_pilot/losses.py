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
