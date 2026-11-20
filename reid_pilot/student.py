"""Small ViT student with a learned token scorer (language-grounded token pruning).

Forward: patch embed -> blocks[:L] on all 128 patches -> scorer predicts which patches matter ->
keep CLS + top-k patches (+ one fused token) -> blocks[L:] -> CLS feature.

The scorer is trained only by distillation from the teacher's relevance map (relevance KD), so the
hard top-k needs no gradient. During training the keep ratio is sampled per batch, which gives one set
of weights that runs at several token budgets ("elastic").
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .prune import N_PATCH, random_scores, select_tokens

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ARCHS = {
    "vit_tiny": "vit_tiny_patch16_224.augreg_in21k_ft_in1k",
    "vit_small": "vit_small_patch16_224.augreg_in21k_ft_in1k",
    "deit_tiny": "deit_tiny_patch16_224.fb_in1k",
    "deit_small": "deit_small_patch16_224.fb_in1k",
}


class TokenScorer(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d // 4), nn.GELU(), nn.Linear(d // 4, 1))

    def forward(self, patches):  # B x N x D -> B x N
        return self.net(patches).squeeze(-1)


class StudentReID(nn.Module):
    def __init__(self, arch="vit_small", num_classes=751, prune_layer=4, teacher_dim=1280,
                 pretrained=True, scorer=True):
        super().__init__()
        import timm
        name = ARCHS.get(arch, arch)
        self.vit = timm.create_model(name, pretrained=pretrained, img_size=(256, 128), num_classes=0)
        d = self.vit.embed_dim
        self.dim = d
        self.prune_layer = prune_layer
        self.scorer = TokenScorer(d) if scorer else None
        self.bnneck = nn.BatchNorm1d(d)
        self.bnneck.bias.requires_grad_(False)
        self.classifier = nn.Linear(d, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)
        self.kd_proj = nn.Linear(d, teacher_dim) if teacher_dim else None  # into the teacher's 1280-d space
        self.register_buffer("mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))

    def forward(self, x, keep_ratio=1.0, criterion="scorer"):
        """x: B x 3 x 256 x 128 in [0,1]. criterion: 'scorer' | 'random' | 'none'."""
        v = self.vit
        t = v.patch_embed((x - self.mean) / self.std)
        t = v._pos_embed(t)
        t = v.patch_drop(t)
        t = v.norm_pre(t)
        scores, keep_idx = None, None
        for i, blk in enumerate(v.blocks):
            if i == self.prune_layer:
                if self.scorer is not None:
                    scores = self.scorer(t[:, 1:])
                if keep_ratio < 1.0 and criterion != "none":
                    s = scores if (criterion == "scorer" and scores is not None) else random_scores(t.shape[0], t.device)
                    t, keep_idx = select_tokens(t, s.detach(), keep_ratio)
            t = blk(t)
        t = v.norm(t)
        feat = t[:, 0]
        bn = self.bnneck(feat)
        out = {"feat": feat, "bn_feat": bn, "scores": scores, "keep_idx": keep_idx}
        if self.training:
            out["logits"] = self.classifier(bn)
        if self.kd_proj is not None:
            out["proj"] = self.kd_proj(feat)
        return out

    def embed(self, x, keep_ratio=1.0, criterion="scorer", space="self"):
        """Test-time feature. space='self' for student-to-student retrieval, 'teacher' to search a
        gallery indexed by the teacher (asymmetric retrieval)."""
        o = self.forward(x, keep_ratio, criterion)
        f = o["proj"] if space == "teacher" else o["bn_feat"]
        return F.normalize(f.float(), dim=1)


class ExportWrapper(nn.Module):
    """Fixed keep ratio, returns (feature, scores) - used for ONNX export and the demo."""

    def __init__(self, student, keep_ratio, space="self"):
        super().__init__()
        self.s, self.keep, self.space = student, keep_ratio, space

    def forward(self, x):
        o = self.s.forward(x, self.keep, "scorer" if self.keep < 1.0 else "none")
        f = o["proj"] if self.space == "teacher" else o["bn_feat"]
        sc = o["scores"] if o["scores"] is not None else torch.zeros(x.shape[0], N_PATCH, device=x.device)
        return F.normalize(f, dim=1), sc
