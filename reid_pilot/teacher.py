"""CLIP-ReID ViT-B/16 teacher, re-implemented so tokens can be pruned inside the network.

Parameter names match the image encoder of the official CLIP-ReID checkpoints
(https://github.com/Syliz517/CLIP-ReID), so the released Market-1501 / MSMT17 weights load directly.
The evaluation feature matches CLIP-ReID's default (TEST.NECK_FEAT 'before'):
concat(ln_post(CLS) [768], ln_post(CLS) @ proj [512]) -> 1280-d, L2-normalised at test time.

Text phrases are encoded with the original OpenAI CLIP ViT-B/16 text tower (CLIP-ReID keeps it frozen),
loaded from Hugging Face ('openai/clip-vit-base-patch16').
"""
import os
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F

from .prune import GRID_H, GRID_W, N_PATCH, center_scores, random_scores, select_tokens

CLIP_MEAN = (0.5, 0.5, 0.5)  # CLIP-ReID person configs use 0.5 / 0.5
CLIP_STD = (0.5, 0.5, 0.5)

# Phrases for the language relevance map: things that carry identity vs things that do not.
PERSON_PHRASES = [
    "a person", "a person's head", "a face", "hair", "a shirt", "a t-shirt", "a jacket", "a coat",
    "a sweater", "a dress", "trousers", "jeans", "shorts", "a skirt", "shoes", "sneakers", "boots",
    "a backpack", "a handbag", "a shoulder bag", "a hat", "arms", "legs",
]
BACKGROUND_PHRASES = [
    "the ground", "the floor", "a road", "pavement", "a wall", "a building", "grass", "a tree",
    "the sky", "a window", "a parked car", "shadow on the ground", "an empty background",
]
TEMPLATE = "a photo of {}."


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class Block(nn.Module):
    def __init__(self, d=768, heads=12):
        super().__init__()
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.ln_1 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(OrderedDict([("c_fc", nn.Linear(d, 4 * d)), ("gelu", QuickGELU()),
                                              ("c_proj", nn.Linear(4 * d, d))]))
        self.ln_2 = nn.LayerNorm(d)

    def forward(self, x, need_cls_attn=False):
        h = self.ln_1(x)
        if need_cls_attn:
            a, w = self.attn(h, h, h, need_weights=True, average_attn_weights=True)
            cls_attn = w[:, 0, 1:]  # B x (T-1): how much CLS attends to each other token
        else:
            a, cls_attn = self.attn(h, h, h, need_weights=False)[0], None
        x = x + a
        x = x + self.mlp(self.ln_2(x))
        return x, cls_attn


class _Transformer(nn.Module):
    def __init__(self, d, layers, heads):
        super().__init__()
        self.resblocks = nn.ModuleList([Block(d, heads) for _ in range(layers)])


class ClipReIDTeacher(nn.Module):
    """Image side of CLIP-ReID ViT-B/16 at 256x128, stride 16 (128 patch tokens)."""

    def __init__(self, width=768, layers=12, heads=12, out_dim=512):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 16, 16, bias=False)
        self.class_embedding = nn.Parameter(torch.zeros(width))
        self.positional_embedding = nn.Parameter(torch.zeros(N_PATCH + 1, width))
        self.ln_pre = nn.LayerNorm(width)
        self.transformer = _Transformer(width, layers, heads)
        self.ln_post = nn.LayerNorm(width)
        self.proj = nn.Parameter(torch.zeros(width, out_dim))
        self.register_buffer("mean", torch.tensor(CLIP_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CLIP_STD).view(1, 3, 1, 1))
        self.depth = layers
        self.text_pos = None  # set by set_text_features
        self.text_neg = None
        nn.init.normal_(self.class_embedding, std=0.02)
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(self.proj, std=width ** -0.5)

    # ------------------------------------------------------------------ loading
    @classmethod
    def from_checkpoint(cls, path, map_location="cpu"):
        model = cls()
        sd = torch.load(path, map_location=map_location)
        text = None
        if isinstance(sd, dict) and "state_dict" in sd:
            sd = sd["state_dict"]
        if isinstance(sd, dict) and "model" in sd and "text_pos" in sd:  # demo bundle format (export_demo.py)
            text = (sd["text_pos"], sd["text_neg"])
            sd = {"image_encoder." + k: v for k, v in sd["model"].items()}
        sd = {k.replace("module.", ""): v for k, v in sd.items()}
        img = {k[len("image_encoder."):]: v.float() for k, v in sd.items() if k.startswith("image_encoder.")}
        if not img:
            raise ValueError(f"{path} has no image_encoder.* keys; is it a CLIP-ReID ViT checkpoint?")
        if img["positional_embedding"].shape[0] != N_PATCH + 1:
            raise ValueError("This checkpoint was not trained at 256x128 with stride 16 "
                             f"(pos embed {tuple(img['positional_embedding'].shape)}). Use ViT-CLIP-ReID, not SIE-OLP.")
        missing, unexpected = model.load_state_dict(img, strict=False)
        missing = [m for m in missing if m not in ("mean", "std")]
        if missing or unexpected:
            raise ValueError(f"Checkpoint mismatch. missing={missing[:5]} unexpected={unexpected[:5]}")
        if text is not None:
            model.set_text_features(*text)
        print(f"[teacher] loaded {len(img)} tensors from {os.path.basename(path)}")
        return model

    # ------------------------------------------------------------------ text side
    def set_text_features(self, pos, neg):
        """pos: P x 512, neg: Q x 512 text embeddings (unnormalised is fine)."""
        self.text_pos = F.normalize(pos.float(), dim=-1).to(self.proj.device)
        self.text_neg = F.normalize(neg.float(), dim=-1).to(self.proj.device)

    # ------------------------------------------------------------------ forward
    def embed(self, x):
        """x: B x 3 x 256 x 128 in [0,1] -> B x 129 x 768 tokens after ln_pre."""
        x = (x - self.mean) / self.std
        x = self.conv1(x).flatten(2).transpose(1, 2)
        cls = self.class_embedding.to(x.dtype).expand(x.shape[0], 1, -1)
        x = torch.cat([cls, x], 1) + self.positional_embedding.to(x.dtype)
        return self.ln_pre(x)

    def head(self, x):
        """Final tokens -> dict with the 1280-d ReID feature and projected tokens."""
        x = self.ln_post(x)
        xp = x @ self.proj
        return {"feat": torch.cat([x[:, 0], xp[:, 0]], 1), "tokens_proj": xp, "cls768": x[:, 0]}

    def forward(self, x, keep_ratio=1.0, prune_layer=4, criterion="none", scores=None, fuse=True,
                drop_index=None, need_maps=False):
        """Optionally prune patch tokens before block `prune_layer`.

        criterion: 'none' | 'random' | 'center' | 'attn' (CLS attention in block prune_layer-1, computed
                   online) | 'given' (use `scores`, e.g. a language relevance map from a full pass).
        drop_index: optional LongTensor B -> remove exactly that one patch at the input (identity-information probe).
        need_maps: also return per-layer CLS attention maps (for analysis figures).
        """
        t = self.embed(x)
        if drop_index is not None:  # remove one patch per sample, before any block
            b = t.shape[0]
            keep = torch.ones(b, N_PATCH, dtype=torch.bool, device=t.device)
            keep[torch.arange(b), drop_index] = False
            patches = t[:, 1:][keep].view(b, N_PATCH - 1, -1)
            t = torch.cat([t[:, :1], patches], 1)
        maps, keep_idx = [], None
        for i, blk in enumerate(self.transformer.resblocks):
            if i == prune_layer and criterion != "none" and keep_ratio < 1.0:
                b = t.shape[0]
                if criterion == "random":
                    s = random_scores(b, t.device)
                elif criterion == "center":
                    s = center_scores(b, t.device)
                elif criterion == "attn":
                    s = last_attn
                elif criterion == "given":
                    s = scores
                else:
                    raise ValueError(criterion)
                t, keep_idx = select_tokens(t, s, keep_ratio, fuse=fuse)
            if need_maps == "last":  # only the last block's CLS attention (cheaper than every block)
                want_map = i == self.depth - 1
            else:
                want_map = bool(need_maps)
            want = want_map or (criterion == "attn" and i == prune_layer - 1)
            t, a = blk(t, need_cls_attn=want)
            if want:
                last_attn = a[:, :N_PATCH] if a is not None else None
                if want_map:
                    maps.append(a)
        out = self.head(t)
        out["keep_idx"] = keep_idx
        if need_maps:
            out["cls_attn"] = maps
        return out

    @torch.no_grad()
    def kd_targets(self, x, target="lang"):
        """One unpruned pass -> (1280-d feature, relevance map B x 128) for distillation.
        target='lang': language relevance map. target='attn': log of the last block's CLS attention."""
        if target == "attn":
            out = self.forward(x, need_maps="last")
            return out["feat"].float(), torch.log(out["cls_attn"][-1].float() + 1e-8)
        out = self.forward(x)
        tok = F.normalize(out["tokens_proj"][:, 1:].float(), dim=-1)
        lang = (tok @ self.text_pos.T).amax(-1) - (tok @ self.text_neg.T).amax(-1)
        return out["feat"].float(), lang

    @torch.no_grad()
    def relevance_maps(self, x):
        """One full pass -> per-patch maps (B x 128 each) used as pruning criteria and analysis targets.

        lang:   max similarity to person phrases minus max similarity to background phrases
        clssim: cosine between each patch's projected token and the image's CLS feature (language-free)
        attn_last: CLS attention in the last block
        """
        out = self.forward(x, need_maps=True)
        tok = F.normalize(out["tokens_proj"][:, 1:].float(), dim=-1)  # B x 128 x 512
        cls = F.normalize(out["tokens_proj"][:, :1].float(), dim=-1)
        maps = {"clssim": (tok * cls).sum(-1), "attn_last": out["cls_attn"][-1].float(),
                "feat": out["feat"].float()}
        if self.text_pos is not None:
            sp = (tok @ self.text_pos.T).amax(-1)
            sn = (tok @ self.text_neg.T).amax(-1)
            maps["lang"] = sp - sn
        return maps


# ---------------------------------------------------------------------- text encoder
def encode_phrases(phrases, device="cpu", cache_path=None, model_name="openai/clip-vit-base-patch16"):
    """Encode phrases with the frozen OpenAI CLIP ViT-B/16 text tower. Returns len(phrases) x 512."""
    if cache_path and os.path.exists(cache_path):
        cached = torch.load(cache_path)
        if cached.get("phrases") == list(phrases):
            return cached["emb"]
    from transformers import CLIPModel, CLIPTokenizer  # imported lazily: only needed once
    tok = CLIPTokenizer.from_pretrained(model_name)
    model = CLIPModel.from_pretrained(model_name).to(device).eval()
    with torch.no_grad():
        inp = tok([TEMPLATE.format(p) for p in phrases], padding=True, return_tensors="pt").to(device)
        # text_model + text_projection is what get_text_features computes; calling them directly works on
        # transformers 4.x and 5.x (5.x returns an output object from get_text_features instead of a tensor)
        out = model.text_model(input_ids=inp["input_ids"], attention_mask=inp["attention_mask"])
        pooled = out.pooler_output if hasattr(out, "pooler_output") else out[1]
        emb = model.text_projection(pooled).float().cpu()
    if cache_path:
        torch.save({"phrases": list(phrases), "emb": emb}, cache_path)
    return emb


def build_teacher(ckpt_path, device, text_cache=None, allow_random=False):
    """Load the teacher and its text features. allow_random=True gives a random teacher for smoke tests."""
    if ckpt_path and os.path.exists(ckpt_path):
        teacher = ClipReIDTeacher.from_checkpoint(ckpt_path)
    elif allow_random:
        print("[teacher] WARNING: no checkpoint found, using a RANDOM teacher (smoke test only)")
        teacher = ClipReIDTeacher()
    else:
        raise FileNotFoundError(f"Teacher checkpoint not found: {ckpt_path}")
    teacher = teacher.to(device).eval()
    try:
        pos = encode_phrases(PERSON_PHRASES, device, cache_path=text_cache and text_cache + ".pos.pt")
        neg = encode_phrases(BACKGROUND_PHRASES, device, cache_path=text_cache and text_cache + ".neg.pt")
    except Exception as e:  # no internet in a smoke test
        if not allow_random:
            raise
        print(f"[teacher] WARNING: text encoder unavailable ({type(e).__name__}); using random text features")
        g = torch.Generator().manual_seed(0)
        pos, neg = torch.randn(len(PERSON_PHRASES), 512, generator=g), torch.randn(len(BACKGROUND_PHRASES), 512, generator=g)
    teacher.set_text_features(pos, neg)
    for p in teacher.parameters():
        p.requires_grad_(False)
    return teacher
