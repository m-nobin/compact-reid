"""Pilot 2: cross-dataset person ReID with a composed teacher, token pruning and confident adaptive budgets.

Stages (each writes into <out>/v2_results.json, so a stage can be re-run alone):
  e1  cross-dataset baselines without any training:
        S   = CLIP-ReID specialist (Market or MSMT17 weights)
        G   = original OpenAI CLIP ViT-B/16 image encoder (generalist, never fine-tuned for ReID)
        cat = concat(S, G) features;  wise = weight-space interpolation (1-a)*G + a*S  (WiSE-FT)
      each with and without per-camera feature normalisation (CCN, Song et al., ICLR 2025),
      plus a camera-bias score (how well a 10-NN vote on the features predicts the camera).
  e2  composed teacher: frozen S reads frozen G through small cross-attention bridges (in the spirit of
      CALM, Bansal et al., ICLR 2024). Only the bridges train, on the source set, with ID losses and a
      consistency loss under simulated camera changes. 'self' is the control with no G (S reads itself).
  e3  does dropping background tokens reduce camera bias on an unseen dataset? (teacher, training-free)
  e4  student with an attention-taught token scorer, then per-image token budgets with a threshold
      calibrated on UNLABELLED target images (Learn-then-Test, as in Confident Adaptive Language Modeling,
      Schuster et al., NeurIPS 2022): the pruned result must agree with the full-token result.

No target labels are used for training, model selection or calibration. Labels of the target test split are
read only to report mAP / Rank-1.
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .data import CachedSplit, PKSampler, gpu_augment, make_synthetic_market, photo_norm, prepare_dataset
from .evaluate import evaluate, extract
from .losses import CrossEntropyLabelSmooth, triplet_hard
from .prune import N_PATCH, random_scores
from .teacher import ClipReIDTeacher

OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)


# ====================================================================== models
def load_specialist(path, device, allow_random=False):
    if path and os.path.exists(path):
        m = ClipReIDTeacher.from_checkpoint(path)
    elif allow_random:
        print(f"[v2] WARNING: {path} not found, RANDOM specialist (smoke test only)")
        m = ClipReIDTeacher()
    else:
        raise FileNotFoundError(path)
    for p in m.parameters():
        p.requires_grad_(False)
    return m.to(device).eval()


def _resize_pos(pos, new_hw=(16, 8)):
    """197 x D CLIP position embedding (14 x 14 grid) -> (1 + 16*8) x D, bilinear, as CLIP-ReID does."""
    cls, grid = pos[:1], pos[1:]
    g = int(round(grid.shape[0] ** 0.5))
    grid = grid.reshape(1, g, g, -1).permute(0, 3, 1, 2)
    grid = F.interpolate(grid, size=new_hw, mode="bilinear", align_corners=False)
    return torch.cat([cls, grid.permute(0, 2, 3, 1).reshape(new_hw[0] * new_hw[1], -1)], 0)


def load_generalist(device, name="openai/clip-vit-base-patch16", allow_random=False):
    """Original CLIP ViT-B/16 image encoder in the same module layout as the specialist."""
    g = ClipReIDTeacher()
    try:
        from transformers import CLIPModel
        sd = CLIPModel.from_pretrained(name).state_dict()
        v, new = "vision_model.", {}
        new["class_embedding"] = sd[v + "embeddings.class_embedding"]
        new["conv1.weight"] = sd[v + "embeddings.patch_embedding.weight"]
        new["positional_embedding"] = _resize_pos(sd[v + "embeddings.position_embedding.weight"].float())
        for a, b in (("ln_pre", "pre_layrnorm"), ("ln_post", "post_layernorm")):
            new[a + ".weight"], new[a + ".bias"] = sd[v + b + ".weight"], sd[v + b + ".bias"]
        for i in range(12):
            p, q = f"{v}encoder.layers.{i}.", f"transformer.resblocks.{i}."
            new[q + "attn.in_proj_weight"] = torch.cat([sd[p + f"self_attn.{n}_proj.weight"] for n in "qkv"])
            new[q + "attn.in_proj_bias"] = torch.cat([sd[p + f"self_attn.{n}_proj.bias"] for n in "qkv"])
            new[q + "attn.out_proj.weight"], new[q + "attn.out_proj.bias"] = sd[p + "self_attn.out_proj.weight"], sd[p + "self_attn.out_proj.bias"]
            for a, b in (("ln_1", "layer_norm1"), ("ln_2", "layer_norm2"), ("mlp.c_fc", "mlp.fc1"), ("mlp.c_proj", "mlp.fc2")):
                new[q + a + ".weight"], new[q + a + ".bias"] = sd[p + b + ".weight"], sd[p + b + ".bias"]
        new["proj"] = sd["visual_projection.weight"].T.contiguous()
        missing, unexpected = g.load_state_dict({k: t.float() for k, t in new.items()}, strict=False)
        missing = [m for m in missing if m not in ("mean", "std")]
        assert not missing and not unexpected, (missing[:4], unexpected[:4])
        print(f"[v2] generalist: loaded {len(new)} tensors from {name}")
    except Exception as e:
        if not allow_random:
            raise
        print(f"[v2] WARNING: generalist unavailable ({type(e).__name__}), RANDOM weights (smoke test only)")
    g.mean.copy_(torch.tensor(OPENAI_MEAN).view(1, 3, 1, 1))
    g.std.copy_(torch.tensor(OPENAI_STD).view(1, 3, 1, 1))
    for p in g.parameters():
        p.requires_grad_(False)
    return g.to(device).eval()


def wise_ft(s, g, alpha):
    """Weight-space ensemble: (1 - alpha) * generalist + alpha * specialist (Wortsman et al., CVPR 2022)."""
    m = ClipReIDTeacher()
    sd_s, sd_g = s.state_dict(), g.state_dict()
    out = {}
    for k, t in sd_s.items():
        out[k] = t.clone() if k in ("mean", "std") else (1 - alpha) * sd_g[k].to(t.device) + alpha * t
    m.load_state_dict(out)
    return m.to(next(s.parameters()).device).eval()


def run_blocks(model, t, start, end, collect=()):
    """Run transformer blocks [start, end); return (tokens, {layer: tokens after that many blocks})."""
    got = {}
    for i in range(start, end):
        t, _ = model.transformer.resblocks[i](t)
        if i + 1 in collect:
            got[i + 1] = t
    return t, got


class Bridge(nn.Module):
    """Anchor tokens read augmenting-model tokens: x <- x + CrossAttn(LN(x), LN(W g)). Starts as identity."""

    def __init__(self, d=768, d_aug=768, heads=8):
        super().__init__()
        self.proj = nn.Linear(d_aug, d)
        self.ln_q, self.ln_kv = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.out = nn.Linear(d, d)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, g):
        kv = self.ln_kv(self.proj(g))
        a = self.attn(self.ln_q(x), kv, kv, need_weights=False)[0]
        return x + self.out(a)


class Composer(nn.Module):
    """Frozen specialist S (anchor) + frozen generalist G (augmenting model) + trainable bridges.

    mode='compose': bridges read G's tokens.  mode='self': bridges read S's own earlier tokens (control:
    same number of new parameters, no second model)."""

    def __init__(self, s, g, num_classes, anchor_layers=(9, 10, 11), aug_layers=(6, 9, 12), mode="compose"):
        super().__init__()
        self.s, self.g, self.mode = s, g, mode
        self.anchor_layers, self.aug_layers = tuple(anchor_layers), tuple(aug_layers)
        self.bridges = nn.ModuleList([Bridge() for _ in anchor_layers])
        self.bn = nn.BatchNorm1d(1280)
        self.bn.bias.requires_grad_(False)
        self.classifier = nn.Linear(1280, num_classes, bias=False)
        nn.init.normal_(self.classifier.weight, std=0.001)

    def trainable(self):
        return [p for n, p in self.named_parameters() if not n.startswith(("s.", "g.")) and p.requires_grad]

    def forward(self, x):
        first = min(self.anchor_layers)
        with torch.no_grad():
            if self.mode == "compose":
                _, aug = run_blocks(self.g, self.g.embed(x), 0, max(self.aug_layers), collect=self.aug_layers)
                t, _ = run_blocks(self.s, self.s.embed(x), 0, first)
            else:  # self: read the specialist's own tokens from earlier layers
                lay = tuple(min(l, first) for l in self.aug_layers)
                t, aug = run_blocks(self.s, self.s.embed(x), 0, first, collect=lay)
                aug = {l: aug[min(l, first)] for l in self.aug_layers}
        for i in range(first, self.s.depth):
            if i in self.anchor_layers:
                j = self.anchor_layers.index(i)
                t = self.bridges[j](t, aug[self.aug_layers[j]])
            t, _ = self.s.transformer.resblocks[i](t)
        out = self.s.head(t)
        if self.training:
            out["logits"] = self.classifier(self.bn(out["feat"].float()))
        return out


def virtual_camera(x, groups=None):
    """Simulate a different camera: brightness, contrast, gamma, colour cast, saturation, blur, noise.
    x: B x 3 x H x W in [0, 1]. Without `groups` every image gets its own random camera. With `groups` (B integers)
    all images of a group share ONE random camera, so a batch holds several images "seen by the same camera";
    group 0 is left as it is (the real camera)."""
    b, dev = x.shape[0], x.device
    if groups is None:
        n, pick = b, torch.arange(b, device=dev)
    else:
        n, pick = int(groups.max()) + 1, groups
    u = lambda lo, hi: torch.empty(n, 1, 1, 1, device=dev).uniform_(lo, hi)[pick]
    y = x.clamp(1e-4, 1) ** u(0.7, 1.5)
    y = y * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.2)[pick]  # colour temperature
    grey = y.mean(1, keepdim=True)
    y = grey + (y - grey) * u(0.4, 1.4)
    mean = y.mean((1, 2, 3), keepdim=True)
    y = (mean + (y - mean) * u(0.6, 1.4)) * u(0.7, 1.3)
    h, w = y.shape[-2:]
    if groups is None:
        f = float(np.random.uniform(1.0, 2.5))  # resolution loss (one factor per batch keeps it fast)
        if f > 1.1:
            y = F.interpolate(F.interpolate(y, size=(int(h / f), int(w / f)), mode="bilinear", align_corners=False),
                              size=(h, w), mode="bilinear", align_corners=False)
    else:
        for gid in range(1, n):  # one resolution per virtual camera
            f = float(np.random.uniform(1.0, 2.5))
            sel = groups == gid
            if f > 1.1 and sel.any():
                y[sel] = F.interpolate(F.interpolate(y[sel], size=(int(h / f), int(w / f)), mode="bilinear", align_corners=False),
                                       size=(h, w), mode="bilinear", align_corners=False)
    y = (y + torch.randn_like(y) * u(0.0, 0.03)).clamp(0, 1)
    if groups is not None:
        y = torch.where((groups == 0)[:, None, None, None], x, y)
    return y


# ====================================================================== test-time tools
def ccn(feats, cams):
    """Camera-specific feature normalisation: per camera, subtract the mean and divide by the std of the
    (unlabelled) features from that camera. feats: list of arrays sharing a camera vocabulary."""
    allf, allc = np.concatenate(feats), np.concatenate(cams)
    out = np.empty_like(allf)
    for c in np.unique(allc):
        m = allc == c
        out[m] = (allf[m] - allf[m].mean(0)) / (allf[m].std(0) + 1e-6)
    out /= np.linalg.norm(out, axis=1, keepdims=True) + 1e-12
    res, s = [], 0
    for f in feats:
        res.append(out[s:s + len(f)])
        s += len(f)
    return res


def ccn_from(cal_feats, cal_cams, feats, cams):
    """Camera-specific normalisation with statistics from a SEPARATE set of unlabelled images of the same cameras
    (the site's calibration images), then applied to the test features. Nothing is estimated from the test images.
    A camera without calibration images falls back to the statistics of all calibration images."""
    gm, gs = cal_feats.mean(0), cal_feats.std(0) + 1e-6
    stats = {int(c): (cal_feats[cal_cams == c].mean(0), cal_feats[cal_cams == c].std(0) + 1e-6) for c in np.unique(cal_cams)}
    res = []
    for f, c in zip(feats, cams):
        out = np.empty_like(f)
        for cc in np.unique(c):
            m, sd = stats.get(int(cc), (gm, gs))
            out[c == cc] = (f[c == cc] - m) / sd
        res.append(out / (np.linalg.norm(out, axis=1, keepdims=True) + 1e-12))
    return res


def evaluate_sim(sim, q_pids, g_pids, q_cams, g_cams, chunk=512):
    """mAP and Rank-1 from a query x gallery similarity matrix (same protocol as evaluate(): a gallery image with the
    query's identity AND camera is ignored)."""
    sim = torch.as_tensor(sim, dtype=torch.float32).cpu()
    qp, gp, qc, gc = (torch.as_tensor(np.asarray(x)) for x in (q_pids, g_pids, q_cams, g_cams))
    aps, r1 = [], []
    for s0 in range(0, sim.shape[0], chunk):
        sm = sim[s0:s0 + chunk].clone()
        same = gp[None, :] == qp[s0:s0 + chunk, None]
        junk = same & (gc[None, :] == qc[s0:s0 + chunk, None])
        sm[junk] = -1e9
        order = sm.argsort(dim=1, descending=True)
        rel = (same & ~junk).gather(1, order).float()
        nrel = rel.sum(1)
        ok = nrel > 0
        prec = rel.cumsum(1) / torch.arange(1, rel.shape[1] + 1)[None, :]
        aps.append(((prec * rel).sum(1) / nrel.clamp(min=1))[ok])
        r1.append(rel[:, 0][ok])
    return {"mAP": float(torch.cat(aps).mean()) * 100, "R1": float(torch.cat(r1).mean()) * 100}


def cohort_r(f, cf, cc, k=10):
    """For every image (rows of f) and every camera c of the cohort: mean similarity to its k nearest cohort images of
    camera c. Returns (R: n x C tensor, cams: the C camera ids, r_any: the same without camera ids, as a fallback)."""
    sim = torch.as_tensor(f) @ torch.as_tensor(cf).T
    cams = [int(c) for c in np.unique(cc)]
    cols = [torch.from_numpy(np.nonzero(np.asarray(cc) == c)[0]) for c in cams]
    R = torch.stack([sim[:, ix].topk(min(k, len(ix)), dim=1).values.mean(1) for ix in cols], 1)
    return R, cams, sim.topk(min(k, sim.shape[1]), dim=1).values.mean(1)


def cohort_norm_scores(qf, gf, q_cams, g_cams, cf, cc, k=10, lam=1.0, paired=True):
    """Cross-camera cohort normalisation of retrieval scores (site calibration, no training, no identity label):
        s'(q, g) = s(q, g) - lam/2 * [ r(q, camera of g) + r(g, camera of q) ]
    r(x, c) = mean similarity of x to its k nearest unlabelled cohort images from camera c (the site's calibration
    images). It is CSLS with cameras as the domains and a cohort in place of the test set. A camera without cohort
    images falls back to the whole cohort. paired=False ignores camera ids (the plain cohort / QB-Norm-style ablation)."""
    s = torch.as_tensor(qf) @ torch.as_tensor(gf).T
    Rq, cams, aq = cohort_r(qf, cf, cc, k)
    Rg, _, ag = cohort_r(gf, cf, cc, k)
    if not paired:
        return s - 0.5 * lam * (aq[:, None] + ag[None, :])
    Rq, Rg = torch.cat([Rq, aq[:, None]], 1), torch.cat([Rg, ag[:, None]], 1)     # last column = fallback
    pos = {c: i for i, c in enumerate(cams)}
    gi = torch.as_tensor([pos.get(int(c), len(cams)) for c in g_cams])
    qi = torch.as_tensor([pos.get(int(c), len(cams)) for c in q_cams])
    return s - 0.5 * lam * (Rq[:, gi] + Rg[:, qi].T)


def cohort_reciprocity(cf, cc, k=10, r=3):
    """Cross-camera reciprocity inside the cohort, measured on the cohort-normalised scores (each image's own entry
    is left out of its neighbour means). Label-free: uses camera ids only."""
    f = torch.as_tensor(cf)
    S = f @ f.T
    S2 = S.clone()
    S2.fill_diagonal_(-9.0)
    cams = np.unique(cc)
    R = torch.stack([S2[:, torch.from_numpy(np.nonzero(np.asarray(cc) == c)[0])].topk(k, dim=1).values.mean(1) for c in cams], 1)
    ci = torch.from_numpy(np.searchsorted(cams, np.asarray(cc)))
    A = R[:, ci]
    Sn = S - 0.5 * (A + A.T)
    c = torch.from_numpy(np.asarray(cc))
    Sn = Sn.masked_fill(c[:, None] == c[None, :], -9.0)
    top = Sn.topk(r, dim=1).indices
    return 100 * float((top[top[:, 0]] == torch.arange(len(f))[:, None]).any(1).float().mean())


def camera_knn(gf, cams, k=10, device="cpu", chunk=2048):
    """Camera bias: accuracy of predicting an image's camera from its k nearest neighbours' cameras.
    Returns (accuracy %, chance % = share of the largest camera)."""
    g = torch.from_numpy(gf).to(device)
    c = torch.from_numpy(cams).to(device)
    ncam = int(cams.max()) + 1
    hit = 0
    for s in range(0, len(g), chunk):
        sim = g[s:s + chunk] @ g.T
        sim[torch.arange(sim.shape[0]), torch.arange(s, s + sim.shape[0])] = -2  # leave one out
        nn_c = c[sim.topk(k, dim=1).indices]
        votes = F.one_hot(nn_c, ncam).sum(1)
        hit += (votes.argmax(1) == c[s:s + chunk]).sum().item()
    return 100.0 * hit / len(g), 100.0 * np.bincount(cams).max() / len(cams)


def report(name, qf, gf, q, g, device, store, with_ccn=True):
    m = evaluate(qf, gf, q.pids, g.pids, q.camids, g.camids)
    row = {"mAP": round(m["mAP"], 2), "R1": round(m["R1"], 2)}
    acc, chance = camera_knn(gf, g.camids, device=device)
    row["cam_knn"], row["cam_chance"] = round(acc, 1), round(chance, 1)
    if with_ccn:
        q2, g2 = ccn([qf, gf], [q.camids, g.camids])
        m2 = evaluate(q2, g2, q.pids, g.pids, q.camids, g.camids)
        row["mAP_ccn"], row["R1_ccn"] = round(m2["mAP"], 2), round(m2["R1"], 2)
        row["cam_knn_ccn"] = round(camera_knn(g2, g.camids, device=device)[0], 1)
    store[name] = row
    print(f"  {name:34s} mAP {row['mAP']:5.1f} R1 {row['R1']:5.1f} | cam-kNN {row['cam_knn']:5.1f} (chance {row['cam_chance']:.0f})"
          + (f" | +CCN mAP {row['mAP_ccn']:5.1f} R1 {row['R1_ccn']:5.1f} cam-kNN {row['cam_knn_ccn']:5.1f}" if with_ccn else ""), flush=True)
    return row


def l2(a):
    return a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)


# ====================================================================== stages
def stage_e1(ctx, res):
    dev, sets = ctx["device"], ctx["sets"]
    g_model = ctx["G"]()
    out = res.setdefault("e1", {})
    for src, s_key in (("market", "S_ma"), ("msmt17", "S_ms")):
        if ctx[s_key] is None:
            continue
        s_model = ctx[s_key]()
        wise = {a: wise_ft(s_model, g_model, a) for a in (0.9, 0.7, 0.5)}
        for tgt, (q, g) in sets.items():
            key = f"{src}->{tgt}"
            print(f"[e1] {key}", flush=True)
            store = out.setdefault(key, {})
            fs = [extract(lambda x: s_model(x)["feat"], sp, dev) for sp in (q, g)]
            fg = ctx["gfeat"].get(tgt)
            if fg is None:
                fg = ctx["gfeat"][tgt] = [extract(lambda x: g_model(x)["feat"], sp, dev) for sp in (q, g)]
            report("S (CLIP-ReID specialist)", fs[0], fs[1], q, g, dev, store)
            report("G (original CLIP, zero-shot)", fg[0], fg[1], q, g, dev, store)
            report("concat(S, G)", l2(np.concatenate([fs[0], fg[0]], 1)), l2(np.concatenate([fs[1], fg[1]], 1)), q, g, dev, store)
            for a, wm in wise.items():
                fw = [extract(lambda x: wm(x)["feat"], sp, dev) for sp in (q, g)]
                report(f"WiSE-FT alpha={a}", fw[0], fw[1], q, g, dev, store)
            ctx["sfeat"][key] = fs
        del wise
        ctx["free"](s_key)


def stage_e2(ctx, res, mode="compose", tag=None):
    """Train the bridges on Market train only; evaluate on every test set. Fixed schedule, no target peeking."""
    dev, args = ctx["device"], ctx["args"]
    train = ctx["train"]()
    n_cls = int(train.pids.max()) + 1
    model = Composer(ctx["S_ma"](), ctx["G"](), n_cls, mode=mode).to(dev)
    params = model.trainable()
    print(f"[e2:{mode}] trainable parameters: {sum(p.numel() for p in params) / 1e6:.1f} M", flush=True)
    opt = torch.optim.AdamW(params, lr=args.e2_lr, weight_decay=0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    ce = CrossEntropyLabelSmooth()
    sampler = PKSampler(train.pids, 16, 4, seed=args.seed)
    spe = len(sampler.epoch())
    total, step, log = args.e2_epochs * spe, 0, []
    for ep in range(args.e2_epochs):
        model.train()
        model.s.eval(); model.g.eval()
        t0, sums, n = time.time(), {}, 0
        for idx in sampler.epoch():
            lr = args.e2_lr * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * step / total))) * min(1.0, (step + 1) / (2 * spe))
            for gr in opt.param_groups:
                gr["lr"] = lr
            xw = gpu_augment(train.batch(idx, dev), erase_p=0.0)       # same geometry for both views
            xs = gpu_augment(virtual_camera(xw), flip_p=0.0, pad=0, erase_p=0.5)  # new "camera" + erasing
            y = torch.as_tensor(train.pids[idx], device=dev)
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                with torch.no_grad():
                    clean = model.s(xw)["feat"].float()
                o = model(xs)
                f = o["feat"].float()
                losses = {"id": ce(o["logits"], y), "tri": triplet_hard(f, y),
                          "cons": args.e2_w_cons * (1 - F.cosine_similarity(f, clean, dim=1)).mean()}
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            n += 1
            step += 1
            if args.smoke and n >= 2:
                break
        rec = {"epoch": ep + 1, "sec": round(time.time() - t0, 1), **{k: round(v / n, 4) for k, v in sums.items()}}
        log.append(rec)
        print(f"[e2:{mode}] " + " ".join(f"{k} {v}" for k, v in rec.items()), flush=True)
    model.eval()
    out = res.setdefault("e2", {}).setdefault(tag or mode, {"log": log})
    for tgt, (q, g) in ctx["sets"].items():
        fq, fg = (extract(lambda x: model(x)["feat"], sp, dev) for sp in (q, g))
        report(f"{tag or mode}: market->{tgt}", fq, fg, q, g, dev, out)
    torch.save({k: v for k, v in model.state_dict().items() if not k.startswith(("s.", "g."))},
               os.path.join(args.out, f"composer_{mode}.pt"))
    del model
    ctx["free"]("train")


def stage_e3(ctx, res):
    """Teacher, training-free: prune query AND gallery to the same budget; does camera bias drop?"""
    dev, out = ctx["device"], res.setdefault("e3", {})
    pairs = [("market", "S_ma", [t for t in ctx["sets"] if t != "market"][:1])]
    if ctx["S_ms"] is not None:
        pairs.append(("msmt17", "S_ms", ["market"]))
    for src, s_key, tgts in pairs:
        s_model = ctx[s_key]()

        def pruned(x, keep, crit):
            if crit == "attn_last":
                sc = s_model(x, need_maps="last")["cls_attn"][-1].float()
                return s_model(x, keep, 4, "given", scores=sc)["feat"]
            return s_model(x, keep, 4, "random")["feat"]

        for tgt in tgts:
            q, g = ctx["sets"][tgt]
            store = out.setdefault(f"{src}->{tgt}", {})
            print(f"[e3] {src}->{tgt}", flush=True)
            fs = ctx["sfeat"].get(f"{src}->{tgt}") or [extract(lambda x: s_model(x)["feat"], sp, dev) for sp in (q, g)]
            report("no pruning (128 tokens)", fs[0], fs[1], q, g, dev, store)
            for keep in (0.5, 0.35):
                for crit in ("attn_last", "random"):
                    fq, fg = (extract(lambda x: pruned(x, keep, crit), sp, dev) for sp in (q, g))
                    report(f"keep {int(keep * 100)}% by {crit}", fq, fg, q, g, dev, store)
        ctx["free"](s_key)


def stage_e5(ctx, res):
    """Two specialists from different sites (Market-1501 and MSMT17 weights), no MSMT17 data used here:
    feature concat, weight averaging, then bridges that let the Market model read the MSMT17 model."""
    dev, out = ctx["device"], res.setdefault("e5", {})
    a, b = ctx["S_ma"](), ctx["S_ms"]()
    soups = {w: wise_ft(a, b, w) for w in (0.5, 0.7)}  # w = weight of the Market model
    for tgt, (q, g) in ctx["sets"].items():
        store = out.setdefault(f"market+msmt17->{tgt}", {})
        print(f"[e5] market+msmt17->{tgt}", flush=True)
        fa = [extract(lambda x: a(x)["feat"], sp, dev) for sp in (q, g)]
        fb = [extract(lambda x: b(x)["feat"], sp, dev) for sp in (q, g)]
        report("concat(S_market, S_msmt17)", l2(np.concatenate([fa[0], fb[0]], 1)), l2(np.concatenate([fa[1], fb[1]], 1)), q, g, dev, store)
        for w, m in soups.items():
            f = [extract(lambda x: m(x)["feat"], sp, dev) for sp in (q, g)]
            report(f"weight average {w}", f[0], f[1], q, g, dev, store)
    del soups
    ctx["G"] = ctx["S_ms"]  # the augmenting model is now the MSMT17 specialist
    stage_e2(ctx, res, "compose", tag="compose_msmt17")


def merge_models(models, theta0, how, lam=1.0, density=0.2):
    """Merge fine-tuned models that share the starting point theta0.
    how='arith': theta0 + lam * sum of task vectors.  how='ties': trim, elect sign, disjoint mean (TIES)."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        taus = [sd[k].float() - t0.float() for sd in sds]
        if how == "arith":
            d = lam * sum(taus)
        else:
            trimmed = []
            for tau in taus:
                flat = tau.abs().flatten()
                thr = flat.kthvalue(max(1, int(flat.numel() * (1 - density)))).values
                trimmed.append(torch.where(tau.abs() >= thr, tau, torch.zeros_like(tau)))
            stack = torch.stack(trimmed)
            agree = (torch.sign(stack) == torch.sign(stack.sum(0))) & (stack != 0)
            d = lam * (stack * agree).sum(0) / agree.sum(0).clamp(min=1)
        out[k] = t0.float() + d
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def stage_e6(ctx, res):
    """Which way of merging two site specialists is best on an unseen site, and does the label-free
    camera-bias score pick it? Also saves the 50:50 average as a teacher checkpoint for the student."""
    dev, out = ctx["device"], res.setdefault("e6", {})
    a, b, g0 = ctx["S_ma"](), ctx["S_ms"](), ctx["G"]()
    cands = {f"average {w}": (lambda w=w: wise_ft(a, b, w)) for w in (0.3, 0.4, 0.5, 0.6)}
    cands.update({f"task arithmetic {l}": (lambda l=l: merge_models([a, b], g0, "arith", l)) for l in (0.6, 0.8, 1.0)})
    cands.update({f"TIES {l}": (lambda l=l: merge_models([a, b], g0, "ties", l)) for l in (0.7, 1.0)})
    for name, make in cands.items():
        m = make()
        print(f"[e6] {name}", flush=True)
        for tgt, (q, g) in ctx["sets"].items():
            f = [extract(lambda x: m(x)["feat"], sp, dev) for sp in (q, g)]
            report(f"{name} ->{tgt}", f[0], f[1], q, g, dev, out.setdefault(f"market+msmt17->{tgt}", {}))
        del m
    m = wise_ft(a, b, 0.5)
    torch.save({"image_encoder." + k: v.cpu() for k, v in m.state_dict().items() if k not in ("mean", "std")},
               os.path.join(ctx["args"].out, "merged_market_msmt17.pth"))


def consensus_merge(a, b, theta0, ca=1.0, cb=1.0, stats=None):
    """theta0 + ca * (part of the mean update where both sites move a weight the same way)
              + cb * (part where they move it in opposite ways). ca = cb = 1 is the plain average."""
    sd0, sda, sdb, out = theta0.state_dict(), a.state_dict(), b.state_dict(), {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sda[k].clone()
            continue
        ta, tb = sda[k].float() - t0.float(), sdb[k].float() - t0.float()
        agree = (torch.sign(ta) == torch.sign(tb)).float()
        mean = (ta + tb) / 2
        out[k] = t0.float() + ca * agree * mean + cb * (1 - agree) * mean
        if stats is not None and ta.numel() > 1:
            stats[k] = {"n": ta.numel(), "agree": round(agree.mean().item(), 4),
                        "cos": round(torch.nn.functional.cosine_similarity(ta.flatten(), tb.flatten(), dim=0).item(), 4),
                        "norm_a": round(ta.norm().item(), 4), "norm_b": round(tb.norm().item(), 4),
                        "cons_share": round(((agree * mean).norm() ** 2 / mean.norm().clamp(min=1e-12) ** 2).item(), 4)}
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def stage_e7(ctx, res):
    """Where does identity live in the two specialists' updates: in the part they agree on, or the part they
    disagree on? Splits the average update by sign agreement and tests each part alone and re-weighted."""
    dev, out = ctx["device"], res.setdefault("e7", {})
    a, b, g0 = ctx["S_ma"](), ctx["S_ms"](), ctx["G"]()
    stats = {}
    consensus_merge(a, b, g0, 1, 1, stats)
    n = sum(v["n"] for v in stats.values())
    out["update_geometry"] = {
        "sign_agreement": round(sum(v["agree"] * v["n"] for v in stats.values()) / n, 4),
        "cosine_all": round(sum(v["cos"] * v["norm_a"] * v["norm_b"] for v in stats.values())
                            / (sum(v["norm_a"] ** 2 for v in stats.values()) ** 0.5 * sum(v["norm_b"] ** 2 for v in stats.values()) ** 0.5), 4),
        "per_block_cos": {f"block{i}": round(sum(v["cos"] * v["n"] for k, v in stats.items() if f"resblocks.{i}." in k)
                                             / max(1, sum(v["n"] for k, v in stats.items() if f"resblocks.{i}." in k)), 4) for i in range(12)}}
    print("[e7] geometry", json.dumps(out["update_geometry"]), flush=True)
    grid = [(1, 0), (0, 1), (2, 0), (2, 1), (1.5, 1), (1.5, 0.5), (1, 0.5)]
    for ca, cb in grid:
        m = consensus_merge(a, b, g0, ca, cb)
        name = f"agree x{ca} + conflict x{cb}"
        print(f"[e7] {name}", flush=True)
        for tgt, (q, g) in ctx["sets"].items():
            f = [extract(lambda x: m(x)["feat"], sp, dev) for sp in (q, g)]
            report(f"{name} ->{tgt}", f[0], f[1], q, g, dev, out.setdefault(f"market+msmt17->{tgt}", {}))
        del m


def stage_e8(ctx, res):
    """Every student checkpoint in --out on every test set, in three feature spaces:
    bn = after the BN neck (shaped by the identity loss), feat = backbone CLS, proj = projected into the teacher's space."""
    import glob
    from .student import build_student
    dev, out = ctx["device"], res.setdefault("e8", {})
    for ck in sorted(glob.glob(os.path.join(ctx["args"].out, "student_*.pt"))):
        st = torch.load(ck, map_location="cpu")
        model = build_student(st["args"]["arch"], st["num_classes"], st["args"]["layer"], teacher_dim=1280, pretrained=False,
                              scorer=st["args"]["variant"] == "kdprune")
        model.load_state_dict(st["model"])
        model = model.to(dev).eval()
        name = os.path.basename(ck)[8:-3]

        def feats(split, keep):
            o3 = {"bn": [], "feat": [], "proj": []}
            with torch.no_grad():
                for i in range(0, len(split), 256):
                    x = split.batch(slice(i, i + 256), dev)
                    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                        o = model(x, keep, "scorer" if keep < 1 else "none")
                    for a, b in (("bn", "bn_feat"), ("feat", "feat"), ("proj", "proj")):
                        o3[a].append(F.normalize(o[b].float(), dim=1).cpu())
            return {a: torch.cat(v).numpy() for a, v in o3.items()}

        for tgt, (q, g) in ctx["sets"].items():
            print(f"[e8] {name} ->{tgt}", flush=True)
            store = out.setdefault(name, {}).setdefault(tgt, {})
            gf = feats(g, 1.0)
            for keep in (1.0, 0.5, 0.35):
                qf = feats(q, keep)
                for sp in ("bn", "feat", "proj"):
                    report(f"{sp} keep {int(keep * 100)}%", qf[sp], gf[sp], q, g, dev, store, with_ccn=(keep == 1.0))
        del model


def load_any(path, device):
    """A specialist in either format: a CLIP-ReID checkpoint, or a 12-block model saved by reid_pilot.train."""
    sd = torch.load(path, map_location="cpu")
    if isinstance(sd, dict) and "model" in sd and any(k.startswith("vit.") for k in sd["model"]):
        m = ClipReIDTeacher()
        m.load_state_dict({k[4:]: v.float() for k, v in sd["model"].items() if k.startswith("vit.")})
        for q in m.parameters():
            q.requires_grad_(False)
        return m.to(device).eval()
    return load_specialist(path, device)


def merge_consensus(models, theta0, beta=1.0):
    """K specialists: theta0 + (part of the mean update where all agree in sign) + beta * (the rest)."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        taus = torch.stack([sd[k].float() - t0.float() for sd in sds])
        sg = torch.sign(taus)
        agree = (sg == sg[0]).all(0).float()
        mean = taus.mean(0)
        out[k] = t0.float() + agree * mean + beta * (1 - agree) * mean
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def stage_e10(ctx, res):
    """A specialist we trained ourselves (--ckpt_extra, named --extra_site) merged with the public ones."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("e10", {})
    a, b, g0 = ctx["S_ma"](), ctx["S_ms"](), ctx["G"]()
    c = load_any(args.ckpt_extra, dev)
    x = args.extra_site
    cands = {f"{x} specialist alone": lambda: c,
             f"msmt17+{x} average": lambda: merge_consensus([b, c], g0, 1.0),
             f"msmt17+{x} agree + 0.5 conflict": lambda: merge_consensus([b, c], g0, 0.5),
             f"msmt17+{x} agree only": lambda: merge_consensus([b, c], g0, 0.0),
             f"market+{x} average": lambda: merge_consensus([a, c], g0, 1.0),
             f"market+msmt17+{x} average": lambda: merge_consensus([a, b, c], g0, 1.0),
             f"market+msmt17+{x} agree + 0.5 conflict": lambda: merge_consensus([a, b, c], g0, 0.5)}
    for name, make in cands.items():
        m = make()
        print(f"[e10] {name}", flush=True)
        for tgt, (q, g) in ctx["sets"].items():
            f = [extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g)]
            report(name, f[0], f[1], q, g, dev, out.setdefault(tgt, {}))
        if m is not c:
            del m


def merge_scaled(models, theta0, lam):
    """theta0 + lam * (mean update of the specialists). lam = 1 is the plain average."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        out[k] = t0.float() + lam * torch.stack([sd[k].float() - t0.float() for sd in sds]).mean(0)
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def stage_e11(ctx, res):
    """Leave-one-site-out merging with a specialist for a further site (--ckpt_extra2, --extra2_site)."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("e11", {})
    a, b, g0 = ctx["S_ma"](), ctx["S_ms"](), ctx["G"]()
    d, y = load_any(args.ckpt_extra2, dev), args.extra2_site
    cands = {f"{y} specialist alone": lambda: d,
             f"market+msmt17+{y} average": lambda: merge_consensus([a, b, d], g0, 1.0),
             f"market+msmt17+{y} agree + 0.5 conflict": lambda: merge_consensus([a, b, d], g0, 0.5),
             f"market+msmt17+{y} mean x1.25": lambda: merge_scaled([a, b, d], g0, 1.25),
             f"market+msmt17+{y} mean x1.5": lambda: merge_scaled([a, b, d], g0, 1.5),
             f"msmt17+{y} average": lambda: merge_consensus([b, d], g0, 1.0),
             f"market+{y} average": lambda: merge_consensus([a, d], g0, 1.0)}
    if args.ckpt_extra:
        c, x = load_any(args.ckpt_extra, dev), args.extra_site
        cands.update({f"msmt17+{y}+{x} average": lambda: merge_consensus([b, d, c], g0, 1.0),
                      f"msmt17+{y}+{x} agree + 0.5 conflict": lambda: merge_consensus([b, d, c], g0, 0.5),
                      f"msmt17+{y}+{x} mean x1.25": lambda: merge_scaled([b, d, c], g0, 1.25),
                      f"{y}+{x} average": lambda: merge_consensus([d, c], g0, 1.0),
                      f"market+msmt17+{y}+{x} average": lambda: merge_consensus([a, b, d, c], g0, 1.0)})
    for name, make in cands.items():
        m = make()
        print(f"[e11] {name}", flush=True)
        for tgt, (q, g) in ctx["sets"].items():
            f = [extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g)]
            report(name, f[0], f[1], q, g, dev, out.setdefault(tgt, {}))
        if m is not d:
            del m


def merge_weighted(models, theta0, w):
    """theta0 + sum_k w_k * (theta_k - theta0). With w on the simplex this is a convex mix of the specialists."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        out[k] = t0.float() + sum(wi * (sd[k].float() - t0.float()) for wi, sd in zip(w, sds))
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(next(theta0.parameters()).device).eval()


def simplex_grid(k, step):
    n = int(round(1 / step))

    def rec(k, n):
        if k == 1:
            yield (n,)
            return
        for i in range(n + 1):
            for r in rec(k - 1, n - i):
                yield (i,) + r
    return [tuple(i / n for i in c) for c in rec(k, n)]


class SubSplit:
    """A fixed subset of a cached split, with the interface extract() needs."""

    def __init__(self, split, idx):
        self.s, self.idx = split, np.sort(idx)
        self.pids, self.camids = split.pids[self.idx], split.camids[self.idx]

    def __len__(self):
        return len(self.idx)

    def batch(self, sl, device):
        return self.s.batch(self.idx[sl], device)


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)).astype(float), np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


def xcam_scores(cf, cams, device="cpu", r=3, k=10, tau=0.05):
    """Label-free scores of a feature space from unlabelled images with camera ids only. All use, for each image,
    only its neighbours seen by OTHER cameras, so a space that groups images by camera scores badly on all of them.
      xrecip   share of images that are among the r nearest other-camera neighbours of their own nearest
               other-camera neighbour (cross-camera reciprocity; higher = more consistent matches)
      xmargin  nearest other-camera similarity minus the mean of the next k-1 (higher = sharper matches)
      xent     entropy of softmax(similarity / tau) over the 50 nearest other-camera images (lower = sharper)"""
    f = torch.from_numpy(cf).to(device)
    c = torch.from_numpy(np.asarray(cams)).to(device)
    sim = f @ f.T
    sim = sim.masked_fill(c[:, None] == c[None, :], -2.0)          # other cameras only
    top = sim.topk(min(50, sim.shape[1] - 1), dim=1)
    nn1 = top.indices[:, 0]
    back = top.indices[nn1][:, :r]                                  # the r nearest other-camera neighbours of that neighbour
    recip = (back == torch.arange(len(f), device=device)[:, None]).any(1).float().mean().item()
    margin = (top.values[:, 0] - top.values[:, 1:k].mean(1)).mean().item()
    p = torch.softmax(top.values / tau, dim=1)
    ent = -(p * torch.log(p.clamp(min=1e-12))).sum(1).mean().item()
    return {"cal_xrecip": round(100 * recip, 2), "cal_xmargin": round(margin, 4), "cal_xent": round(ent, 4)}


SITE_TRAIN = {"cuhk03-detected": lambda args: (os.path.join(args.cuhk, "detected"), "cuhk03d_site"),
              "market": lambda args: (args.market, "market")}


def stage_e12(ctx, res):
    """Site-calibrated merge. On unlabelled TRAIN-split images of the new site (camera ids only, no identity
    label, no test image) score every convex mix of the specialists that never saw that site by how well its
    features predict the camera, and keep the mix that predicts it least. Test mAP is computed for every mix
    only to report how well the label-free score tracks it."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("e12", {})
    g0 = ctx["G"]()
    pool = {"market": ctx["S_ma"](), "msmt17": ctx["S_ms"]()}
    if args.ckpt_extra:
        pool[args.extra_site] = load_any(args.ckpt_extra, dev)
    if args.ckpt_extra2:
        pool[args.extra2_site] = load_any(args.ckpt_extra2, dev)
    sites = {"cuhk03-detected": ("cuhk03", os.path.join(args.cuhk, "detected") if args.cuhk else None, "cuhk03d_site"),
             "market": ("market", args.market, "market")}
    for tgt, (home, root, cname) in sites.items():
        names = [n for n in pool if not n.startswith(home)]
        if tgt not in ctx["sets"] or len(names) < 2 or (args.e12_targets and tgt not in args.e12_targets):
            continue
        train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
        cal = SubSplit(train, np.random.default_rng(args.e12_cal_seed).choice(len(train), min(args.e12_ncal, len(train)), replace=False))
        q, g = ctx["sets"][tgt]
        models = [pool[n] for n in names]
        grid = simplex_grid(len(names), args.e12_step if len(names) > 2 else 0.1)
        uni = tuple(1.0 / len(names) for _ in names)
        if uni not in grid:
            grid.append(uni)
        print(f"[e12] target {tgt}: specialists {names}, {len(grid)} mixes, {len(cal)} unlabelled calibration images", flush=True)
        rows, store = [], {}
        for w in grid:
            m = merge_weighted(models, g0, w)
            cf = extract(lambda z: m(z)["feat"], cal, dev)
            bias = camera_knn(cf, cal.camids, device=dev)[0]
            t = torch.from_numpy(cf[:1500]).to(dev)
            unif = float(torch.log(torch.exp(-2 * torch.cdist(t, t).pow(2)).mean()))
            name = "+".join(f"{x:.2f}" for x in w)
            f = [extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g)]
            r = report(name, f[0], f[1], q, g, dev, store)
            q2, g2 = ccn_from(cf, cal.camids, [f[0], f[1]], [q.camids, g.camids])   # camera statistics from the calibration images
            m2 = evaluate(q2, g2, q.pids, g.pids, q.camids, g.camids)
            r["mAP_ccn_cal"], r["R1_ccn_cal"] = round(m2["mAP"], 2), round(m2["R1"], 2)
            c2 = ccn_from(cf, cal.camids, [cf], [cal.camids])[0]                     # the cohort itself, camera-normalised
            m3 = evaluate_sim(cohort_norm_scores(q2, g2, q.camids, g.camids, c2, cal.camids), q.pids, g.pids, q.camids, g.camids)
            r["mAP_cal"], r["R1_cal"] = round(m3["mAP"], 2), round(m3["R1"], 2)     # camera statistics + cohort normalisation
            r["cal_xrecip_ccn"] = xcam_scores(c2, cal.camids, dev)["cal_xrecip"]     # label-free scores after each calibration step
            r["cal_xrecip_norm"] = round(cohort_reciprocity(c2, cal.camids), 2)
            xs = xcam_scores(cf, cal.camids, dev)
            rows.append({"w": [round(x, 4) for x in w], "cal_cam_knn": round(bias, 2), "cal_unif": round(unif, 4), **xs, **r})
            print(f"    calibration: cam-kNN {bias:.2f} uniformity {unif:.3f} " + " ".join(f"{a[4:]} {b}" for a, b in xs.items()), flush=True)
            del m
        pick = min(rows, key=lambda r: r["cal_cam_knn"])
        unirow = next(r for r in rows if np.allclose(r["w"], uni, atol=1e-3))
        best = max(rows, key=lambda r: r["mAP"])
        rho = spearman([r["cal_cam_knn"] for r in rows], [r["mAP"] for r in rows])
        rhos = {k: round(spearman([r[k] for r in rows], [r["mAP"] for r in rows]), 3) for k in ("cal_unif", "cal_xrecip", "cal_xmargin", "cal_xent")}
        print(f"[e12] {tgt}: Spearman with test mAP over the mixes: cam-kNN {rho:.2f} " + " ".join(f"{k[4:]} {v:.2f}" for k, v in rhos.items()), flush=True)
        out[tgt] = {"specialists": names, "n_cal": len(cal), "mixes": rows, "selected": pick, "uniform": unirow,
                    "oracle_not_usable": best, "spearman_bias_vs_mAP": round(rho, 3), "spearman_others_vs_mAP": rhos}
        print(f"[e12] {tgt}: selected w={pick['w']} mAP {pick['mAP']:.1f} R1 {pick['R1']:.1f} (CCN {pick['mAP_ccn']:.1f}, from calibration {pick['mAP_ccn_cal']:.1f}) | "
              f"uniform mAP {unirow['mAP']:.1f} R1 {unirow['R1']:.1f} (CCN {unirow['mAP_ccn']:.1f}, from calibration {unirow['mAP_ccn_cal']:.1f}/{unirow['R1_ccn_cal']:.1f}) | "
              f"best on test (not usable) w={best['w']} mAP {best['mAP']:.1f} | Spearman(bias, mAP) {rho:.2f}", flush=True)


def merge_rule(models, theta0, rule, p=1.0):
    """Data-free server rules, applied per weight tensor to the updates tau_k = theta_k - theta0.
      scale  theta0 + p * mean(tau)                                   (p = 1 is the plain average)
      norm   the merged update is rescaled so that its norm is p x the mean norm of the single-site updates
      bal    each site's update is first rescaled to the mean norm of the sites' updates, then averaged (x p)
      stock  Model Stock (Jang et al., ECCV 2024): shrink mean(tau) by t = K cos / (1 + (K-1) cos), cos = mean pairwise
             cosine of the updates; here t ** p
      spec   spectral consensus: SVD of mean(tau); each singular direction is kept in proportion to how equally the
             sites contribute to it (a direction only one site moves along is dropped), weight ** p
      ties   TIES-merging (Yadav et al., NeurIPS 2023), per tensor: keep the fraction p of each update with the largest
             magnitude, elect a sign per entry by summed magnitude, average only the entries that agree with it
      dare   DARE (Yu et al., ICML 2024) with averaging: drop each entry of each update with probability p, rescale the
             rest by 1 / (1 - p), then average (fixed random seed)
    Returns (model, stats)."""
    sd0, sds, out = theta0.state_dict(), [m.state_dict() for m in models], {}
    K, dev = len(sds), next(theta0.parameters()).device
    fac = []
    for k, t0 in sd0.items():
        if k in ("mean", "std"):
            out[k] = sds[0][k].clone()
            continue
        taus = torch.stack([sd[k].float() - t0.float() for sd in sds]).to(dev)
        mean = taus.mean(0)
        f = taus.flatten(1)
        if rule == "scale" or K == 1:
            new = p * mean
            fac.append(p)
        elif rule == "norm":
            sc = float((p * f.norm(dim=1).mean() / (mean.norm() + 1e-12)).clamp(max=2.0))
            new = sc * mean
            fac.append(sc)
        elif rule == "bal":   # every site's update is first brought to the same norm (their mean norm), then averaged
            nk = f.norm(dim=1)
            w = (nk.mean() / (nk + 1e-12)).clamp(max=4.0)
            new = p * (taus * w.view(-1, *([1] * (taus.dim() - 1)))).mean(0)
            fac.append(float(w.max()))
        elif rule == "stock":
            u = f / (f.norm(dim=1, keepdim=True) + 1e-12)
            c = u @ u.T
            cos = ((c.sum() - c.diag().sum()) / (K * (K - 1))).clamp(min=0)
            sc = float((K * cos / (1 + (K - 1) * cos)) ** p)
            new = sc * mean
            fac.append(sc)
        elif rule == "spec":
            if mean.dim() >= 2 and min(mean.flatten(1).shape) > 1:
                U, S, Vh = torch.linalg.svd(mean.flatten(1), full_matrices=False)
                C = torch.stack([((U.T @ t.flatten(1)) * Vh).sum(1) for t in taus])        # K x r: each site along each direction
                w = C.mean(0) ** 2 / (C ** 2).mean(0).clamp(min=1e-30)                     # 1 = all sites agree, 1/K = one site only
                a = ((K * w - 1) / (K - 1)).clamp(0, 1) ** p
                new = ((U * (S * a)) @ Vh).reshape(mean.shape)
                fac.append(float((S * a).norm() / (S.norm() + 1e-12)))
            else:
                new = mean
        elif rule == "ties":
            if f.shape[1] > 1:
                kth = max(1, int(round((1 - p) * f.shape[1])))
                thr = f.abs().float().kthvalue(min(kth, f.shape[1]), dim=1, keepdim=True).values if p < 1 else torch.zeros(K, 1, device=dev)
                tr = torch.where(f.abs() >= thr, f, torch.zeros_like(f))
            else:
                tr = f
            sign = torch.sign(tr.sum(0, keepdim=True))
            agree = (torch.sign(tr) == sign) & (tr != 0)
            new = ((tr * agree).sum(0) / agree.sum(0).clamp(min=1)).reshape(mean.shape)
            fac.append(float(new.norm() / (mean.norm() + 1e-12)))
        elif rule == "dare":
            gen = torch.Generator(device=dev).manual_seed(len(out))
            keep = (torch.rand(taus.shape, generator=gen, device=dev) >= p).float()
            new = (taus * keep).mean(0) / max(1 - p, 1e-6)
            fac.append(float(new.norm() / (mean.norm() + 1e-12)))
        else:
            raise ValueError(rule)
        out[k] = (t0.float().to(dev) + new).cpu()
    m = ClipReIDTeacher()
    m.load_state_dict(out)
    return m.to(dev).eval(), {"factor_mean": round(float(np.mean(fac)), 3), "factor_min": round(float(np.min(fac)), 3),
                              "factor_max": round(float(np.max(fac)), 3)}


def stage_mix(ctx, res):
    """Any uniform merge given on the command line: --mix "label=ms+/path/a.pt+/path/b.pt[@1.25]".
    'ms' and 'ma' are the public MSMT17 and Market specialists; a path is any checkpoint load_any reads.
    @x scales the mean update. Every merge is tested on every target set; --mix_save keeps the merged encoder."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("mix", {})
    g0 = ctx["G"]()
    cache = {}

    def get(tok):
        if tok not in cache:
            cache[tok] = ctx["S_ms"]() if tok == "ms" else ctx["S_ma"]() if tok == "ma" else load_any(tok, dev)
        return cache[tok]

    for spec in args.mix:
        name, rhs = spec.split("=", 1)
        lam, rule = 1.0, "scale"
        if "@" in rhs:
            rhs, lam = rhs.rsplit("@", 1)
            if ":" in lam:
                rule, lam = lam.split(":", 1)
            lam = float(lam)
        toks = rhs.split("+")
        models = [get(t) for t in toks]
        if len(models) == 1 and lam == 1.0 and rule == "scale":
            m, st = models[0], {}
        elif rule == "scale":
            m, st = merge_scaled(models, g0, lam), {}
        else:
            m, st = merge_rule(models, g0, rule, lam)
            res.setdefault("mix_rule_stats", {})[name] = st
        print(f"[mix] {name}: {len(models)} model(s), rule {rule} {lam} {st}", flush=True)
        for tgt, (q, g) in ctx["sets"].items():
            if args.mix_targets and tgt not in args.mix_targets:
                continue
            if args.mix_pnorm != "only":
                f = [extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g)]
                report(name, f[0], f[1], q, g, dev, out.setdefault(tgt, {}))
                if args.mix_dump and tgt in SITE_TRAIN:   # features for offline work on site calibration (development target only)
                    root, cname = SITE_TRAIN[tgt](args)
                    train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
                    tf = extract(lambda z: m(z)["feat"], train, dev)
                    os.makedirs(args.mix_dump, exist_ok=True)
                    fn = os.path.join(args.mix_dump, f"{tgt}__{''.join(ch if ch.isalnum() else '_' for ch in name)}.npz")
                    np.savez(fn, qf=f[0].astype(np.float16), gf=f[1].astype(np.float16), q_pids=q.pids, q_cams=q.camids,
                             g_pids=g.pids, g_cams=g.camids, tf=tf.astype(np.float16), t_cams=train.camids,
                             t_pids_diagnostic_only=train.pids)
                    print(f"    dumped {fn} ({os.path.getsize(fn) / 1e6:.0f} MB, {len(tf)} train-split images)", flush=True)
            if args.mix_pnorm:  # the same merge with per-image photometric standardisation of the input
                f = [extract(lambda z: m(photo_norm(z))["feat"], sp, dev) for sp in (q, g)]
                report(name + " +pnorm", f[0], f[1], q, g, dev, out.setdefault(tgt, {}))
        for lam in (args.mix_neg_lams if args.mix_neg else []):   # subtract a camera task vector (weight-space debiasing)
            cam = get(args.mix_neg)
            sd, sdc, sd0 = m.state_dict(), cam.state_dict(), g0.state_dict()
            m2 = ClipReIDTeacher()
            m2.load_state_dict({k: (v if k in ("mean", "std") else v.float() - lam * (sdc[k].float() - sd0[k].float())) for k, v in sd.items()})
            m2 = m2.to(dev).eval()
            for tgt, (q, g) in ctx["sets"].items():
                if args.mix_targets and tgt not in args.mix_targets:
                    continue
                f = [extract(lambda z: m2(z)["feat"], sp, dev) for sp in (q, g)]
                report(f"{name} - {lam} cam", f[0], f[1], q, g, dev, out.setdefault(tgt, {}))
            del m2
        if args.mix_save:
            os.makedirs(args.mix_save, exist_ok=True)
            torch.save({"model": {"vit." + k: v.cpu() for k, v in m.state_dict().items()}}, os.path.join(args.mix_save, name + ".pt"))
        if len(models) > 1 or lam != 1.0 or rule != "scale":
            del m


# ------------------------------------------------------------------ E16: camera calibration through the depth of the network
def _dcc_depths(spec, depth):
    if spec == "all":
        return list(range(depth + 1))
    if "-" in spec:
        a, b = spec.split("-")
        return list(range(int(a), int(b) + 1))
    return [int(x) for x in spec.split(",")]


def _dcc_moments(z, kind):
    """z: n x T x d tokens. kind 'pos': mean per position and channel (T x d); 'ch': mean per channel (1 x d).
    The std is always per channel, after the mean is removed."""
    z = z.float()
    mu = z.mean(0) if kind == "pos" else z.mean((0, 1)).unsqueeze(0)
    sd = (z - mu).pow(2).mean((0, 1)).sqrt() + 1e-6
    return mu, sd


def dcc_apply(t, cams, st, use_std, rho):
    """Move the tokens of each camera to the reference statistics of this depth. A camera without statistics is left as is."""
    cam_stats, (mu_r, sd_r) = st
    for c in torch.unique(cams).tolist():
        if c not in cam_stats:
            continue
        mu_c, sd_c = cam_stats[c]
        m = cams == c
        z = t[m].float()
        z = (z - mu_c) / sd_c * sd_r + mu_r if use_std else z - rho * (mu_c - mu_r)
        t[m] = z.to(t.dtype)
    return t


@torch.no_grad()
def _dcc_embed(model, split, device, batch=256):
    amp = device.type == "cuda"
    out = []
    for s0 in range(0, len(split), batch):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            t = model.embed(split.batch(slice(s0, s0 + batch), device))
        out.append(t.half() if amp else t.float())
    return torch.cat(out)


@torch.no_grad()
def _dcc_block(model, l, t, device, batch=256):
    amp = device.type == "cuda"
    out = []
    for s0 in range(0, len(t), batch):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            y, _ = model.transformer.resblocks[l](t[s0:s0 + batch])
        out.append(y.half() if amp else y.float())
    return torch.cat(out)


@torch.no_grad()
def dcc_fit(model, cal, device, depths, kind="pos", use_std=False, rho=1.0, ref=None):
    """Per-camera token statistics at the given depths, from unlabelled calibration images (deep camera calibration).

    Depth 0 is the token sequence after the patch embedding; depth l is the output of block l. Statistics are fitted in
    order of depth, each on tokens that already carry the corrections of the shallower depths, so that what is fitted
    is what a test image will meet. The reference at each depth is the calibration set as a whole, or, with `ref`
    (another split, e.g. images of a training site), that set's statistics under the same model without corrections.
    Returns (stats, features of the calibration images after all corrections)."""
    cams = torch.as_tensor(np.asarray(cal.camids), device=device)
    t = _dcc_embed(model, cal, device)
    r = _dcc_embed(model, ref, device) if ref is not None else None
    stats = {}
    for l in range(model.depth + 1):
        if l > 0:
            t = _dcc_block(model, l - 1, t, device)
            if r is not None:
                r = _dcc_block(model, l - 1, r, device)
        if l in depths:
            refm = _dcc_moments(r if r is not None else t, kind)
            st = ({c: _dcc_moments(t[cams == c], kind) for c in torch.unique(cams).tolist()}, refm)
            stats[l] = st
            t = dcc_apply(t, cams, st, use_std, rho)
    amp = device.type == "cuda"
    feats = []
    for s0 in range(0, len(t), 256):
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            feats.append(F.normalize(model.head(t[s0:s0 + 256])["feat"].float(), dim=1).cpu())
    return stats, torch.cat(feats).numpy()


@torch.no_grad()
def dcc_extract(model, split, device, stats, use_std=False, rho=1.0, batch=256):
    """Features of a split with the per-camera corrections applied inside the network (each image by its own camera id)."""
    amp = device.type == "cuda"
    cams_all = np.asarray(split.camids)
    feats = []
    for s0 in range(0, len(split), batch):
        c = torch.as_tensor(cams_all[s0:s0 + batch], device=device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            t = model.embed(split.batch(slice(s0, s0 + batch), device))
            if 0 in stats:
                t = dcc_apply(t, c, stats[0], use_std, rho)
            for l, blk in enumerate(model.transformer.resblocks, 1):
                t, _ = blk(t)
                if l in stats:
                    t = dcc_apply(t, c, stats[l], use_std, rho)
            f = model.head(t)["feat"]
        feats.append(F.normalize(f.float(), dim=1).cpu())
    return torch.cat(feats).numpy()


def stage_dcc(ctx, res):
    """E16. Camera calibration through the depth of the network, training-free, from the unlabelled calibration images.

    The camera statistics used so far act on the final feature only, so they are one linear correction. Here the tokens
    of each camera are moved to common statistics after the patch embedding and after every block, so the correction
    passes through the non-linear layers that follow. Variants (--dcc): "kind:depths:stat:rho[:src]" with
      kind    pos (mean per token position and channel: the camera's average scene in token space) | ch (per channel)
      depths  all | a-b | a,b,c            (0 = after the patch embedding, l = after block l)
      stat    m (mean only) | ms (mean and std)
      rho     strength of the mean correction (1 = full)
      src     reference = unlabelled images of --dcc_src under the same model, in place of the site as a whole
    For every merge (--mix) and target with a train split, three read-outs per variant: plain cosine, + camera
    statistics on the final feature, + cross-camera cohort normalisation. All statistics come from the calibration images."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("dcc", {})
    g0 = ctx["G"]()
    cache = {}

    def get(tok):
        if tok not in cache:
            if tok.startswith("("):   # a site soup: "(a.pt|b.pt|c.pt)" = the average of several models of ONE site
                cache[tok] = merge_scaled([get(t) for t in tok[1:-1].split("|")], g0, 1.0)
            else:
                cache[tok] = ctx["S_ms"]() if tok == "ms" else ctx["S_ma"]() if tok == "ma" else load_any(tok, dev)
        return cache[tok]

    def readouts(fq, fg, fc, q, g, cal):
        ev = lambda a, b: evaluate(a, b, q.pids, g.pids, q.camids, g.camids)
        r = {}
        m = ev(fq, fg)
        r["raw"] = (round(m["mAP"], 2), round(m["R1"], 2))
        q2, g2 = ccn_from(fc, cal.camids, [fq, fg], [q.camids, g.camids])
        c2 = ccn_from(fc, cal.camids, [fc], [cal.camids])[0]
        m = ev(q2, g2)
        r["cam"] = (round(m["mAP"], 2), round(m["R1"], 2))
        m = evaluate_sim(cohort_norm_scores(q2, g2, q.camids, g.camids, c2, cal.camids), q.pids, g.pids, q.camids, g.camids)
        r["cam+norm"] = (round(m["mAP"], 2), round(m["R1"], 2))
        m = evaluate_sim(cohort_norm_scores(fq, fg, q.camids, g.camids, fc, cal.camids), q.pids, g.pids, q.camids, g.camids)
        r["norm"] = (round(m["mAP"], 2), round(m["R1"], 2))
        return r

    for spec in args.mix:
        name, rhs = spec.split("=", 1)
        models = [get(t) for t in rhs.split("+")]
        m = models[0] if len(models) == 1 else merge_scaled(models, g0, 1.0)
        for tgt, (q, g) in ctx["sets"].items():
            if tgt not in SITE_TRAIN or (args.mix_targets and tgt not in args.mix_targets):
                continue
            root, cname = SITE_TRAIN[tgt](args)
            train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
            cal = SubSplit(train, np.random.default_rng(args.e12_cal_seed).choice(len(train), min(args.e12_ncal, len(train)), replace=False))
            src = None
            if args.dcc_src and any(v.endswith(":src") for v in args.dcc):
                sroot, sname = SITE_TRAIN[args.dcc_src](args)
                strain = CachedSplit(prepare_dataset(sroot, args.cache, sname, splits=("train",))["train"])
                src = SubSplit(strain, np.random.default_rng(0).choice(len(strain), min(args.e12_ncal, len(strain)), replace=False))
            fq, fg, fc = (extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g, cal))
            rows = {"none": readouts(fq, fg, fc, q, g, cal)}
            for v in args.dcc:
                if v == "none":
                    continue
                p = v.split(":")
                kind, depths, use_std, rho = p[0], _dcc_depths(p[1], m.depth), p[2] == "ms", float(p[3])
                ref = src if (len(p) > 4 and p[4] == "src") else None
                stats, fc2 = dcc_fit(m, cal, dev, depths, kind, use_std, rho, ref)
                fq2, fg2 = (dcc_extract(m, sp, dev, stats, use_std, rho) for sp in (q, g))
                rows[v] = readouts(fq2, fg2, fc2, q, g, cal)
                del stats
                if dev.type == "cuda":
                    torch.cuda.empty_cache()
            out.setdefault(tgt, {})[name] = rows
            print(f"[dcc] {name} on {tgt}: {len(cal)} calibration images, {len(np.unique(cal.camids))} cameras | mAP / R1: plain cosine | + camera statistics | + cohort normalisation | (cohort normalisation without camera statistics)")
            for v, r in rows.items():
                print(f"  {v:22s} {r['raw'][0]:5.1f} / {r['raw'][1]:5.1f} | {r['cam'][0]:5.1f} / {r['cam'][1]:5.1f} | {r['cam+norm'][0]:5.1f} / {r['cam+norm'][1]:5.1f} | ({r['norm'][0]:5.1f} / {r['norm'][1]:5.1f})", flush=True)
        if len(models) > 1:
            del m


def stage_ens(ctx, res):
    """E18. What the weight merge loses against the specialists used side by side at the site.

    For every --mix "name=a+b+c" and target with a train split: each member alone, the equal-weight merge, and the
    ensemble (the mean of the members' score matrices), each read out as plain cosine | + camera statistics |
    + cohort normalisation. The ensemble costs one forward pass per member: it is a reference, not the proposed model."""
    dev, args = ctx["device"], ctx["args"]
    out = res.setdefault("ens", {})
    g0 = ctx["G"]()
    cache = {}

    def get(tok):
        if tok not in cache:
            cache[tok] = ctx["S_ms"]() if tok == "ms" else ctx["S_ma"]() if tok == "ma" else load_any(tok, dev)
        return cache[tok]

    def three(fq, fg, fc, q, g, cal):
        q2, g2 = ccn_from(fc, cal.camids, [fq, fg], [q.camids, g.camids])
        c2 = ccn_from(fc, cal.camids, [fc], [cal.camids])[0]
        return [(torch.as_tensor(fq) @ torch.as_tensor(fg).T).float(), (torch.as_tensor(q2) @ torch.as_tensor(g2).T).float(),
                cohort_norm_scores(q2, g2, q.camids, g.camids, c2, cal.camids).float()]

    for spec in args.mix:
        name, rhs = spec.split("=", 1)
        toks = rhs.split("+")
        models = [get(t) for t in toks]
        labels = [os.path.basename(os.path.dirname(t)) or t for t in toks]
        for tgt, (q, g) in ctx["sets"].items():
            if tgt not in SITE_TRAIN or (args.mix_targets and tgt not in args.mix_targets):
                continue
            root, cname = SITE_TRAIN[tgt](args)
            train = CachedSplit(prepare_dataset(root, args.cache, cname, splits=("train",))["train"])
            cal = SubSplit(train, np.random.default_rng(args.e12_cal_seed).choice(len(train), min(args.e12_ncal, len(train)), replace=False))
            ev = lambda sm: (lambda e: (round(e["mAP"], 2), round(e["R1"], 2)))(evaluate_sim(sm, q.pids, g.pids, q.camids, g.camids))
            rows, acc = {}, None
            merged = merge_scaled(models, g0, 1.0) if len(models) > 1 else None
            for lab, m in zip(labels + (["merged"] if merged is not None else []), models + ([merged] if merged is not None else [])):
                fq, fg, fc = (extract(lambda z: m(z)["feat"], sp, dev) for sp in (q, g, cal))
                S = three(fq, fg, fc, q, g, cal)
                rows[lab] = [ev(x) for x in S]
                if lab != "merged":
                    acc = S if acc is None else [a + b for a, b in zip(acc, S)]
                else:
                    rows["ensemble + merged"] = [ev((a + b) / (len(models) + 1)) for a, b in zip(acc, S)]
            if len(models) > 1:
                rows["ensemble"] = [ev(a / len(models)) for a in acc]
            del merged
            out.setdefault(tgt, {})[name] = rows
            print(f"[ens] {name} on {tgt}: mAP / R1: plain cosine | + camera statistics | + cohort normalisation")
            for lab, r in rows.items():
                print(f"  {lab:22s} " + " | ".join(f"{a:5.1f} / {b:5.1f}" for a, b in r), flush=True)


def binom_cdf(k, n, p):
    """P(Bin(n, p) <= k), exact, in log space."""
    from math import lgamma, log, exp
    if p <= 0:
        return 1.0
    tot = 0.0
    for i in range(0, int(k) + 1):
        tot += exp(lgamma(n + 1) - lgamma(i + 1) - lgamma(n - i + 1) + i * log(p) + (n - i) * log(1 - p))
    return min(1.0, tot)


def top1(qf, gf, exclude_self=None, device="cpu", chunk=2048):
    g = torch.from_numpy(gf).to(device)
    out = []
    for s in range(0, len(qf), chunk):
        sim = torch.from_numpy(qf[s:s + chunk]).to(device) @ g.T
        if exclude_self is not None:
            sim[torch.arange(sim.shape[0]), torch.from_numpy(exclude_self[s:s + chunk]).to(device)] = -2
        out.append(sim.argmax(1).cpu())
    return torch.cat(out).numpy()


def stage_e4(ctx, res):
    """Student with an attention-taught scorer (Market only), then label-free calibrated adaptive budgets."""
    from . import train as train_mod
    from .student import StudentReID
    dev, args = ctx["device"], ctx["args"]
    tag = f"kdprune-attn_vit_small_s{args.seed}"
    ck = os.path.join(args.out, f"student_{tag}.pt")
    if not os.path.exists(ck):
        ctx["free"]("S_ma"); ctx["free"]("G"); ctx["free"]("train")
        targv = ["--data", args.market, "--ckpt", args.ckpt_market or "none", "--variant", "kdprune", "--relev", "attn",
                 "--epochs", str(args.e4_epochs), "--out", args.out, "--cache", args.cache, "--seed", str(args.seed)]
        if args.smoke:
            targv += ["--smoke", "--arch", "vit_tiny"]
            tag = f"kdprune-attn_vit_tiny_s{args.seed}"
            ck = os.path.join(args.out, f"student_{tag}.pt")
        r = train_mod.main(targv)
        res.setdefault("e4", {})["market_in_domain"] = r["eval"]
        res["e4"]["market_random_drop"] = r.get("eval_random_drop")
    st = torch.load(ck, map_location="cpu")
    model = StudentReID(st["args"]["arch"], st["num_classes"], st["args"]["layer"], teacher_dim=1280, pretrained=False, scorer=True)
    model.load_state_dict(st["model"])
    model = model.to(dev).eval()
    keeps = [0.35, 0.5, 0.7, 1.0]
    out = res.setdefault("e4", {})

    def feats_and_conf(split):
        """Features at every budget + the scorer's confidence: softmax score mass inside the kept tokens."""
        fs = {k: extract(lambda x: model.embed(x, k, "scorer" if k < 1 else "none"), split, dev) for k in keeps}
        conf = []
        with torch.no_grad():
            for s in range(0, len(split), 256):
                x = split.batch(slice(s, s + 256), dev)
                with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                    sc = model(x, 1.0, "none")["scores"].float()
                p = torch.softmax(sc, 1).sort(1, descending=True).values.cumsum(1)
                conf.append(torch.stack([p[:, max(1, int(k * N_PATCH + 0.5)) - 1] for k in keeps[:-1]], 1).cpu())
        return fs, torch.cat(conf).numpy()

    for tgt, (q, g) in ctx["sets"].items():
        print(f"[e4] market->{tgt}", flush=True)
        store = out.setdefault(f"market->{tgt}", {})
        gfs, gconf = feats_and_conf(g)
        qfs, qconf = feats_and_conf(q)
        g_full = gfs[1.0]
        for k in keeps:  # fixed budgets: query pruned, gallery indexed once at full tokens
            report(f"fixed keep {int(k * 100)}%", qfs[k], g_full, q, g, dev, store, with_ccn=(k == 1.0))
        # ---- calibration on unlabelled gallery images of the target site (no identity labels)
        rng = np.random.default_rng(args.seed)
        cal = rng.choice(len(g), size=min(args.e4_ncal, len(g)), replace=False)
        ref = top1(g_full[cal], g_full, exclude_self=cal, device=dev)
        disagree = {k: (top1(gfs[k][cal], g_full, exclude_self=cal, device=dev) != ref) for k in keeps[:-1]}

        def assign(conf, lam):
            """Smallest budget whose kept-score mass reaches lam; otherwise all tokens."""
            b = np.full(len(conf), 1.0)
            for j in reversed(range(len(keeps) - 1)):
                b[conf[:, j] >= lam] = keeps[j]
            return b

        q_ref = top1(qfs[1.0], g_full, device=dev)
        q_dis = {k: (top1(qfs[k], g_full, device=dev) != q_ref) for k in keeps[:-1]}
        grid = np.unique(np.quantile(gconf[cal].ravel(), np.linspace(1, 0, 41)))[::-1]
        for delta in args.e4_deltas:
            chosen = None
            for lam in grid:  # fixed-sequence testing from the safest threshold downwards (Learn then Test)
                b = assign(gconf[cal], lam)
                errs = sum(int(disagree[k][b == k].sum()) for k in keeps[:-1])
                if binom_cdf(errs, len(cal), delta) > args.e4_eps:
                    break
                chosen = lam
            row = {"delta": delta, "lambda": None if chosen is None else float(chosen)}
            if chosen is not None:
                bq = assign(qconf, chosen)
                fq = np.stack([qfs[k][i] for i, k in enumerate(bq)])
                m = evaluate(fq, g_full, q.pids, g.pids, q.camids, g.camids)
                risk = float(np.mean([q_dis[k][i] if k < 1 else False for i, k in enumerate(bq)]))
                perm = rng.permutation(bq)  # control: same budget histogram, assigned at random
                fr = np.stack([qfs[k][i] for i, k in enumerate(perm)])
                mr = evaluate(fr, g_full, q.pids, g.pids, q.camids, g.camids)
                row.update({"mean_keep": round(float(bq.mean()), 3), "hist": {str(k): int((bq == k).sum()) for k in keeps},
                            "mAP": round(m["mAP"], 2), "R1": round(m["R1"], 2), "query_top1_disagreement": round(risk, 4),
                            "random_assign_mAP": round(mr["mAP"], 2), "random_assign_R1": round(mr["R1"], 2)})
            store.setdefault("adaptive", []).append(row)
            print(f"  adaptive delta={delta}: {row}", flush=True)
        store["calibration"] = {"n": int(len(cal)), "eps": args.e4_eps,
                                "top1_disagreement_fixed": {str(k): round(float(disagree[k].mean()), 4) for k in keeps[:-1]}}


# ====================================================================== main
def _stage_anl(ctx, res):
    from .anl import stage_anl
    return stage_anl(ctx, res)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--market", default=None)
    ap.add_argument("--cuhk", default=None, help="CUHK03-NP root holding detected/ and labeled/")
    ap.add_argument("--ckpt_market", default=None)
    ap.add_argument("--ckpt_msmt", default=None)
    ap.add_argument("--ckpt_extra", default=None, help="a third specialist, for stage e10")
    ap.add_argument("--extra_site", default="cuhk03")
    ap.add_argument("--ckpt_extra2", default=None, help="a specialist for a further site, for stage e11")
    ap.add_argument("--extra2_site", default="cuhksysu")
    ap.add_argument("--e12_step", type=float, default=0.25, help="grid step on the simplex for three or more specialists")
    ap.add_argument("--e12_ncal", type=int, default=3000, help="unlabelled calibration images of the new site")
    ap.add_argument("--e12_cal_seed", type=int, default=0, help="which random draw of the calibration images (0 = the draw of seed 1)")
    ap.add_argument("--e12_targets", nargs="*", default=None, help="restrict stage e12 to these targets (default: all)")
    ap.add_argument("--mix", nargs="+", default=[], help='stage mix: "label=ms+/path/a.pt[@scale]"')
    ap.add_argument("--mix_save", default=None, help="stage mix: folder to keep the merged encoders in")
    ap.add_argument("--dcc", nargs="+", default=["pos:all:m:1"], help='stage dcc: variants "kind:depths:stat:rho[:src]"')
    ap.add_argument("--dcc_src", default=None, help="stage dcc: target key whose train split gives the reference statistics for ':src' variants")
    ap.add_argument("--mix_targets", nargs="+", default=[], help="stage mix: test only on these target sets")
    ap.add_argument("--mix_pnorm", choices=("also", "only"), default=None, help="stage mix: test with per-image photometric standardisation")
    ap.add_argument("--mix_dump", default=None, help="stage mix: folder for the query, gallery and train-split features of every merge (offline calibration work)")
    ap.add_argument("--mix_neg", default=None, help="stage mix: a camera-classification checkpoint whose update is subtracted")
    ap.add_argument("--mix_neg_lams", type=float, nargs="+", default=[0.1, 0.25, 0.5])
    ap.add_argument("--out", default="results_v2")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--stages", nargs="+", default=["e1", "e2", "e3", "e4"])
    ap.add_argument("--e2_epochs", type=int, default=12)
    ap.add_argument("--e2_lr", type=float, default=3e-4)
    ap.add_argument("--e2_w_cons", type=float, default=2.0)
    ap.add_argument("--e4_epochs", type=int, default=20)
    ap.add_argument("--e4_ncal", type=int, default=2000)
    ap.add_argument("--e4_eps", type=float, default=0.1)
    ap.add_argument("--e4_deltas", type=float, nargs="+", default=[0.1, 0.2, 0.3])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    if args.smoke:
        args.market = args.market or make_synthetic_market(os.path.join(args.cache, "synthetic"))
        args.e2_epochs, args.e4_epochs, args.e4_ncal = 1, 1, 40

    caches = {"market": prepare_dataset(args.market, args.cache, "market")}
    if args.cuhk:
        for sub in ("detected", "labeled"):
            p = os.path.join(args.cuhk, sub)
            if os.path.isdir(p):
                caches[f"cuhk03-{sub}"] = prepare_dataset(p, args.cache, f"cuhk03{sub[0]}", splits=("query", "gallery"))
    sets = {k: (CachedSplit(v["query"]), CachedSplit(v["gallery"])) for k, v in caches.items()}

    live = {}

    def lazy(key, make):
        def get():
            if key not in live:
                live[key] = make()
            return live[key]
        return get

    def free(key):
        live.pop(key, None)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    ctx = {"device": device, "args": args, "sets": sets, "gfeat": {}, "sfeat": {}, "free": free,
           "train": lazy("train", lambda: CachedSplit(caches["market"]["train"])),
           "G": lazy("G", lambda: load_generalist(device, allow_random=args.smoke)),
           "S_ma": lazy("S_ma", lambda: load_specialist(args.ckpt_market, device, allow_random=args.smoke)),
           "S_ms": lazy("S_ms", lambda: load_specialist(args.ckpt_msmt, device, allow_random=args.smoke)) if (args.ckpt_msmt or args.smoke) else None}

    path = os.path.join(args.out, "v2_results.json")
    res = json.load(open(path)) if os.path.exists(path) else {}
    for st in args.stages:
        t0 = time.time()
        {"e1": stage_e1, "e2": lambda c, r: stage_e2(c, r, "compose"), "e2self": lambda c, r: stage_e2(c, r, "self"),
         "e3": stage_e3, "e4": stage_e4, "e5": stage_e5, "e6": stage_e6, "e7": stage_e7, "e8": stage_e8, "e10": stage_e10, "e11": stage_e11, "e12": stage_e12, "mix": stage_mix, "dcc": stage_dcc, "ens": stage_ens, "anl": _stage_anl}[st](ctx, res)
        res.setdefault("minutes", {})[st] = round((time.time() - t0) / 60, 1)
        with open(path, "w") as fh:
            json.dump(res, fh, indent=1)
        print(f"[v2] stage {st} done in {res['minutes'][st]} min -> {path}", flush=True)
    return res


if __name__ == "__main__":
    main()
