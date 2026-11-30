"""First iteration of the method: train small ViT students on Market-1501.

Variants (one run each):
  base       ID + triplet loss only (what a small ViT gets without a teacher)
  kd         + embedding distillation + relational distillation from the CLIP-ReID teacher
  kdprune    + language-grounded token pruning: a scorer distilled from the teacher's language relevance
             map picks the tokens; keep ratio sampled per batch from --keeps (one model, several budgets)  [ours]
  randprune  same as kdprune but tokens are dropped at random (control: is the criterion what matters?)

Example (Kaggle, two runs at once on the two T4s):
  python -m reid_pilot.train --variant base --gpu 0 ... &
  python -m reid_pilot.train --variant kd   --gpu 1 ... &
"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch

from .data import CachedSplit, GraphSampler, PKSampler, gpu_augment, make_synthetic_market, photo_norm, prepare_dataset
from .evaluate import evaluate, extract
from .latency import count_params, gflops
from .losses import CameraNull, CrossEntropyLabelSmooth, kd_embed, kd_relation, kd_relevance, triplet_camera, triplet_hard
from .student import StudentReID, build_student
from .teacher import build_teacher

VARIANTS = ("base", "kd", "kdprune", "randprune")


def cosine_lr(step, total, warmup, base):
    if step < warmup:
        return base * (0.1 + 0.9 * step / max(1, warmup))
    p = (step - warmup) / max(1, total - warmup)
    return base * (0.01 + 0.99 * 0.5 * (1 + math.cos(math.pi * p)))


def run_frozen(vit, x):
    """All blocks of a frozen ClipReIDTeacher-style encoder, returning the token sequence for its head."""
    t = vit.embed(x)
    for blk in vit.transformer.resblocks:
        t, _ = blk(t, need_cls_attn=False)
    return t


def evaluate_student(model, query, gallery, device, keeps, criterion, teacher_gallery=None, batch=256, pre=None):
    """Query at each keep ratio against a gallery indexed once at full quality (and same-budget for reference)."""
    model.eval()
    out = []
    if pre is not None:  # the same input standardisation as in training
        class _Pre:
            def __init__(self, m): self.m = m
            def __getattr__(self, k): return getattr(self.m, k)
            def embed(self, x, *a, **kw): return self.m.embed(pre(x), *a, **kw)
        model = _Pre(model)
    g_full = extract(lambda x: model.embed(x, 1.0, "none"), gallery, device, batch)
    for keep in keeps:
        crit = "none" if keep >= 1.0 else criterion
        qf = extract(lambda x: model.embed(x, keep, crit), query, device, batch)
        m = evaluate(qf, g_full, query.pids, gallery.pids, query.camids, gallery.camids)
        row = {"keep": keep, "criterion": crit, "gallery": "full", **m}
        if keep < 1.0:  # same budget on both sides, to check the features stay compatible across budgets
            gf = extract(lambda x: model.embed(x, keep, crit), gallery, device, batch)
            row["same_budget_mAP"] = evaluate(qf, gf, query.pids, gallery.pids, query.camids, gallery.camids)["mAP"]
        if teacher_gallery is not None and model.kd_proj is not None:  # asymmetric: student query, teacher gallery
            qa = extract(lambda x: model.embed(x, keep, crit, space="teacher"), query, device, batch)
            a = evaluate(qa, teacher_gallery, query.pids, gallery.pids, query.camids, gallery.camids)
            row["asym_mAP"], row["asym_R1"] = a["mAP"], a["R1"]
        out.append(row)
        print(f"  keep {keep:.2f} [{crit}] mAP {m['mAP']:.1f} R1 {m['R1']:.1f}"
              + (f"  same-budget mAP {row['same_budget_mAP']:.1f}" if "same_budget_mAP" in row else "")
              + (f"  asym mAP {row['asym_mAP']:.1f}" if "asym_mAP" in row else ""))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=None)
    ap.add_argument("--ckpt", default=None, help="CLIP-ReID teacher checkpoint (needed for kd variants)")
    ap.add_argument("--variant", choices=VARIANTS, default="kdprune")
    ap.add_argument("--arch", default="vit_small", help="vit_tiny | vit_small | deit_tiny | deit_small")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--p", type=int, default=16)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--lr", type=float, default=0.008)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup_epochs", type=int, default=5)
    ap.add_argument("--layer", type=int, default=4, help="prune before this block")
    ap.add_argument("--keeps", type=float, nargs="+", default=[1.0, 0.7, 0.5, 0.35])
    ap.add_argument("--w_id", type=float, default=1.0)
    ap.add_argument("--w_tri", type=float, default=1.0)
    ap.add_argument("--w_kd", type=float, default=1.0)
    ap.add_argument("--w_rel", type=float, default=5.0)
    ap.add_argument("--w_relev", type=float, default=1.0)
    ap.add_argument("--relev", choices=("lang", "attn"), default="lang",
                    help="what the token scorer learns: the language relevance map or the teacher's last-block CLS attention")
    ap.add_argument("--teacher_feats", default=None, help="teacher_features_market.pt from the pilot (asymmetric eval)")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--out", default="results")
    ap.add_argument("--cache", default="cache")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_pretrained", action="store_true")
    ap.add_argument("--kd_only", action="store_true", help="no identity labels: distillation losses only")
    ap.add_argument("--student_aug", choices=("std", "vcam"), default="std", help="vcam: student sees a simulated camera change, teacher the clean image")
    ap.add_argument("--extra", default=None, help="second dataset root; its TRAIN images are used WITHOUT labels (distillation only)")
    ap.add_argument("--extra_name", default="extra")
    ap.add_argument("--extra_only", action="store_true", help="train on the unlabelled extra images only (source-free)")
    ap.add_argument("--init", default=None, help="student checkpoint to start from")
    ap.add_argument("--tag_suffix", default="")
    ap.add_argument("--backbone_lr_mult", type=float, default=0.02, help="inheritN students: lr of inherited weights = lr x this")
    ap.add_argument("--extra_n", type=int, default=0, help="use only this many of the unlabelled extra images")
    ap.add_argument("--min_steps", type=int, default=0, help="extra_only: at least this many steps per epoch")
    ap.add_argument("--cam_tri", type=float, default=0.0, help="E13: weight of the camera-aware triplet term")
    ap.add_argument("--cam_null", type=float, default=0.0, help="E13: weight of the camera-offset nulling term")
    ap.add_argument("--dilute_min", type=float, default=1.0,
                    help="E13 dilution training: each step is taken at anchor + a (theta - anchor), a ~ U(dilute_min, 1); 1.0 = off")
    ap.add_argument("--init_vit", default=None, help="start the image encoder from this (merged) model; it is also the dilution anchor")
    ap.add_argument("--init_head", default=None, help="take neck and classifier from this earlier checkpoint of the same site")
    ap.add_argument("--aug_vcam", type=float, default=0.0,
                    help="E13: share of each batch shown through a simulated camera change (colour, contrast, blur, noise)")
    ap.add_argument("--tri", choices=("bh", "sn"), default="bh",
                    help="bh: batch-hard triplet; sn: its scale-normalised form (cannot be lowered by shrinking all distances)")
    ap.add_argument("--stop_after", type=int, default=0, help="stop after this many epochs without saving or testing (collapse trials)")
    ap.add_argument("--lp_epochs", type=float, default=0.0,
                    help="head first: for this many epochs only the neck and classifier train, then everything (LP-FT, Kumar et al. 2022)")
    ap.add_argument("--anchor_rel", type=float, default=0.0,
                    help="keep the in-batch similarity structure of the features close to that of the frozen starting model (weight)")
    ap.add_argument("--guard", type=int, default=1,
                    help="collapse guard: if the triplet term jumps to its margin after a healthy epoch, roll back to the end of "
                         "that epoch and redo the epoch with other batches (0 = off). A healthy run is not changed by it.")
    ap.add_argument("--sampler", choices=("pk", "gs"), default="pk", help="gs: batches of look-alike identities (hard negatives)")
    ap.add_argument("--gs_frac", type=float, default=1.0, help="gs: share of each batch's identities taken from the anchor's nearest ones")
    ap.add_argument("--pnorm", action="store_true", help="E13: per-image photometric standardisation of every input (train and test)")
    ap.add_argument("--vcam_groups", type=int, default=0,
                    help="virtual camera groups: each batch is split into this many groups, every group is shown through ONE shared "
                         "simulated camera (group 0 stays real) and the images of an identity are spread over the groups; "
                         "with --cam_tri the camera-aware triplet then uses these virtual cameras")
    ap.add_argument("--pseudo", default="", help="E21: file of pseudo-identities from reid_pilot.adapt (label-free site adaptation)")
    ap.add_argument("--cam_subset", default="", help="E20: train on the images of these cameras only, e.g. 1,2,3,4 (ids as in the dataset)")
    ap.add_argument("--dcc_train", default="",
                    help="E17: 'kind:depths:stat' (e.g. ch:all:m). The tokens of each camera in the batch are moved to the "
                         "statistics of the whole batch at these depths, so the model is trained in the space that "
                         "deep camera calibration gives at test time")
    ap.add_argument("--dcc_cam", choices=("real", "vgroup"), default="real",
                    help="E17: what counts as a camera in training: the camera label, or the virtual camera group")
    ap.add_argument("--label", choices=("id", "cam"), default="id",
                    help="cam: train to tell the site's cameras apart (gives a camera task vector to subtract at merge time)")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.out, exist_ok=True)
    tag = f"{args.variant}{'-attn' if args.relev == 'attn' and args.variant == 'kdprune' else ''}_{args.arch}_s{args.seed}{args.tag_suffix}"
    args.kd_only = args.kd_only or args.extra_only
    if args.smoke:
        args.data = args.data or make_synthetic_market(os.path.join(args.cache, "synthetic"))
        args.epochs, args.p, args.no_pretrained = min(args.epochs, 2), 4, True

    caches = prepare_dataset(args.data, args.cache, "market")
    train, query, gallery = (CachedSplit(caches[s]) for s in ("train", "query", "gallery"))
    if args.pseudo:   # E21: pseudo-identities from reid_pilot.adapt take the place of the labels; the site's own labels are not used
        pz = np.load(args.pseudo)
        ok = pz["labels"] >= 0
        keep, lab = pz["idx"][ok], pz["labels"][ok]
        n_all = len(train)
        train.images, train.camids = train.images[keep], train.camids[keep]
        train.paths = [train.paths[i] for i in keep]
        train.pids = lab.astype(np.int64)
        print(f"[train] pseudo-identities from {args.pseudo}: {len(train)} of {n_all} images in {len(np.unique(lab))} clusters")
    if args.cam_subset:   # E20: this model of the site sees only some of the site's cameras
        want = [int(c) for c in args.cam_subset.split(",")]
        keep = np.nonzero(np.isin(train.camids, want))[0]
        n_all, ids_all = len(train), len(np.unique(train.pids))
        train.images, train.pids, train.camids = train.images[keep], train.pids[keep], train.camids[keep]
        train.paths = [train.paths[i] for i in keep]
        print(f"[train] camera subset {want}: {len(train)} of {n_all} images, {len(np.unique(train.pids))} of {ids_all} identities")
    labels = train.camids if args.label == "cam" else train.pids
    n_cls = int(labels.max()) + 1
    use_teacher = args.variant != "base"
    teacher = build_teacher(args.ckpt, device, os.path.join(args.cache, "text"), allow_random=args.smoke) if use_teacher else None
    prune = args.variant in ("kdprune", "randprune")
    model = build_student(args.arch, n_cls, args.layer, teacher_dim=1280 if use_teacher else 0,
                          pretrained=not args.no_pretrained, scorer=(args.variant == "kdprune"), init_ckpt=args.ckpt).to(device)

    if args.init:
        model.load_state_dict(torch.load(args.init, map_location="cpu")["model"])
        print(f"[train:{tag}] student initialised from {args.init}")
    if args.init_vit:  # a merged model from the server (round 2 and later)
        sd = torch.load(args.init_vit, map_location="cpu")
        sd = sd["model"] if "model" in sd else sd
        vit_sd = {k[4:]: v.float() for k, v in sd.items() if k.startswith("vit.")} or {k: v.float() for k, v in sd.items()}
        model.vit.load_state_dict(vit_sd)
        print(f"[train:{tag}] image encoder initialised from {args.init_vit}")
    if args.init_head:
        hd = torch.load(args.init_head, map_location="cpu")["model"]
        model.load_state_dict({k: v for k, v in hd.items() if k.startswith(("bnneck.", "classifier."))}, strict=False)
        print(f"[train:{tag}] neck and classifier from {args.init_head}")
    anchor = None
    if args.dilute_min < 1.0:  # the point every site starts from; the server merges updates relative to it
        anchor = {n: p.detach().clone() for n, p in model.named_parameters() if n.startswith("vit.") and p.requires_grad}
    cam_null = CameraNull(int(train.camids.max()) + 1, model.dim) if args.cam_null > 0 else None
    frozen0 = None
    if args.anchor_rel > 0:  # a frozen copy of the starting image encoder (CLIP in round one)
        import copy
        frozen0 = copy.deepcopy(model.vit).eval()
        for q_ in frozen0.parameters():
            q_.requires_grad_(False)
    extra = CachedSplit(prepare_dataset(args.extra, args.cache, args.extra_name, splits=("train",))["train"]) if args.extra else None
    if extra is not None and args.extra_n:
        sel = np.sort(np.random.default_rng(args.seed).choice(len(extra), min(args.extra_n, len(extra)), replace=False))
        extra.images, extra.pids, extra.camids = extra.images[sel], extra.pids[sel], extra.camids[sel]
        print(f"[train:{tag}] using {len(extra)} unlabelled extra images")
    params = [p for p in model.parameters() if p.requires_grad]
    if args.arch.startswith("inherit"):  # inherited CLIP weights move slowly, new parts (scorer, neck) at the full rate
        old = [p for n, p in model.named_parameters() if p.requires_grad and n.startswith("vit.")]
        new = [p for n, p in model.named_parameters() if p.requires_grad and not n.startswith("vit.")]
        opt = torch.optim.AdamW([{"params": old, "mult": args.backbone_lr_mult}, {"params": new, "mult": 1.0}], lr=args.lr, weight_decay=args.wd)
    else:
        opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=args.wd)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    ce = CrossEntropyLabelSmooth()
    sampler = PKSampler(labels, args.p, args.k, seed=args.seed)
    urng = np.random.default_rng(args.seed + 1)
    bs = args.p * args.k

    gs = GraphSampler(labels, args.p, args.k, seed=args.seed, frac=args.gs_frac) if args.sampler == "gs" else None

    def batches(count_only=False):
        if not args.extra_only:
            if gs is None or count_only:
                return sampler.epoch()
            probes = gs.probes()                      # one image per identity, embedded with the current weights
            was = model.training
            model.eval()
            feats = []
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                for i in range(0, len(probes), 256):
                    xb = train.batch(np.sort(probes[i:i + 256]), device)
                    order = np.argsort(np.argsort(probes[i:i + 256]))
                    feats.append(model.embed(photo_norm(xb) if args.pnorm else xb, 1.0, "none")[order].float())
            model.train(was)
            return gs.epoch(torch.cat(feats), steps_per_epoch)
        n_need = max(len(extra) // bs, args.min_steps, 1) * bs
        perm = np.concatenate([urng.permutation(len(extra)) for _ in range(-(-n_need // len(extra)))])[:n_need]
        return [np.sort(perm[i:i + bs]) for i in range(0, len(perm) - bs + 1, bs)]

    dcc_cfg = None
    if args.dcc_train:
        if not args.arch.startswith("inherit"):
            raise SystemExit("--dcc_train needs an inheritN student")
        from .v2 import _dcc_depths
        kd_, dp_, st_ = args.dcc_train.split(":")
        dcc_cfg = (kd_, set(_dcc_depths(dp_, model.vit.depth)), st_ == "ms")
        print(f"[train:{tag}] deep camera calibration in training: {kd_}, depths {sorted(dcc_cfg[1])}, {'mean+std' if dcc_cfg[2] else 'mean'}, cameras = {args.dcc_cam}")

    def dcc_kw(idx, vgroups, n_all):
        if dcc_cfg is None or args.kd_only:
            return {}
        if args.dcc_cam == "vgroup":
            if vgroups is None:
                raise SystemExit("--dcc_cam vgroup needs --vcam_groups")
            c = vgroups
        else:
            c = torch.as_tensor(train.camids[idx], device=device)
        if n_all > c.shape[0]:      # unlabelled extra images form one more camera
            c = torch.cat([c, torch.full((n_all - c.shape[0],), int(c.max()) + 1, device=device, dtype=c.dtype)])
        return {"cams": c, "dcc": dcc_cfg}

    steps_per_epoch = len(batches(count_only=True))
    total, warm = args.epochs * steps_per_epoch, args.warmup_epochs * steps_per_epoch
    ckpt_path = os.path.join(args.out, f"student_{tag}.pt")
    log_path = os.path.join(args.out, f"train_{tag}.log.jsonl")
    start_epoch = 0
    if os.path.exists(ckpt_path + ".partial"):
        st = torch.load(ckpt_path + ".partial", map_location=device)
        model.load_state_dict(st["model"]); opt.load_state_dict(st["opt"]); start_epoch = st["epoch"]
        print(f"[train:{tag}] resumed at epoch {start_epoch}")
    rng = np.random.default_rng(args.seed)
    print(f"[train:{tag}] {n_cls} ids, {len(train)} images, {steps_per_epoch} steps/epoch, device {device}")

    step = start_epoch * steps_per_epoch
    MARGIN = 0.3
    snap, retries, epoch = None, 0, start_epoch
    fake = os.environ.get("REID_FAKE_COLLAPSE") == "1"   # test hook: pretend the triplet term collapsed once
    healthy = float(os.environ.get("REID_GUARD_HEALTHY", 0.6))   # an epoch is healthy if its mean triplet term is below this x margin
    while epoch < args.epochs:
        model.train()
        t0, sums, n = time.time(), {}, 0
        recent, collapsed = [], False
        for idx in batches():
            lr = cosine_lr(step, total, warm, args.lr)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("mult", 1.0)
                if step < args.lp_epochs * steps_per_epoch and g.get("mult", 1.0) != 1.0:
                    g["lr"] = 0.0          # head first: the inherited weights wait
            x = gpu_augment((extra if args.extra_only else train).batch(idx, device))
            y = None if args.kd_only else torch.as_tensor(labels[idx], device=device)
            n_l = x.shape[0]
            if extra is not None and not args.extra_only:  # unlabelled images of the second site join the distillation terms
                x = torch.cat([x, gpu_augment(extra.batch(np.sort(urng.choice(len(extra), n_l, replace=False)), device))])
            vgroups = None
            if args.vcam_groups > 1 and not args.kd_only:
                from .v2 import virtual_camera
                vg = np.zeros(n_l, dtype=np.int64)
                yb = labels[idx]
                for pid in np.unique(yb):          # the images of one identity go to different virtual cameras
                    pos = np.where(yb == pid)[0]
                    vg[pos] = np.resize(rng.permutation(args.vcam_groups), len(pos))
                vgroups = torch.as_tensor(vg, device=device)
                x = torch.cat([virtual_camera(x[:n_l], vgroups), x[n_l:]])
            if args.aug_vcam > 0:
                from .v2 import virtual_camera
                pick = torch.rand(x.shape[0], device=device) < args.aug_vcam
                if pick.any():
                    x = torch.where(pick[:, None, None, None], virtual_camera(x), x)
            if args.pnorm:
                x = photo_norm(x)
            xs = x
            if args.student_aug == "vcam":
                from .v2 import virtual_camera
                xs = virtual_camera(x)
            keep = float(rng.choice(args.keeps)) if prune else 1.0
            cams = torch.as_tensor(train.camids[idx], device=device) if (args.cam_tri > 0 or cam_null is not None) and not args.kd_only and args.label == "id" else None
            if vgroups is not None and cams is not None:
                cams = vgroups                      # camera-aware terms use the virtual cameras
            saved = None
            if anchor is not None:  # dilution training: the loss is taken where a merge would leave this site's update
                a = float(rng.uniform(args.dilute_min, 1.0))
                saved = {}
                with torch.no_grad():
                    for nme, p in model.named_parameters():
                        if nme in anchor:
                            saved[nme] = p.data
                            p.data = anchor[nme] + a * (p.data - anchor[nme])
            with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=device.type == "cuda"):
                if teacher is not None:
                    t_feat, t_lang = teacher.kd_targets(x, args.relev if args.variant == "kdprune" else "lang")
                o = model(xs, keep, "scorer" if args.variant == "kdprune" else "random", **dcc_kw(idx, vgroups, xs.shape[0]))
                tstat = {}
                losses = {} if args.kd_only else {"id": args.w_id * ce(o["logits"][:n_l], y),
                                                  "tri": args.w_tri * triplet_hard(o["feat"][:n_l], y, scale_free=(args.tri == "sn"), stats=tstat)}
                if frozen0 is not None:
                    with torch.no_grad():
                        f0 = frozen0.head(run_frozen(frozen0, xs))["feat"]
                    losses["anchor"] = args.anchor_rel * kd_relation(o["feat"], f0)
                if cams is not None and args.cam_tri > 0:
                    losses["camtri"] = args.cam_tri * triplet_camera(o["feat"][:n_l], y, cams)
                if cams is not None and cam_null is not None:
                    losses["camnull"] = args.cam_null * cam_null(o["feat"][:n_l], y, cams)
                if teacher is not None:
                    losses["kd"] = args.w_kd * kd_embed(o["proj"], t_feat)
                    losses["rel"] = args.w_rel * kd_relation(o["proj"] if args.kd_only else o["feat"], t_feat)
                if args.variant == "kdprune":
                    losses["relev"] = args.w_relev * kd_relevance(o["scores"], t_lang, tau_t=1.0 if args.relev == "attn" else 0.05)
                loss = sum(losses.values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            if saved is not None:  # back to the real weights; the gradient taken at the diluted point is applied to them
                with torch.no_grad():
                    for nme, p in model.named_parameters():
                        if nme in saved:
                            p.data = saved[nme]
            scaler.step(opt)
            scaler.update()
            for k, v in losses.items():
                sums[k] = sums.get(k, 0.0) + v.item()
            for k, v in tstat.items():                # diagnostics, not losses
                sums[k] = sums.get(k, 0.0) + v
            n += 1
            step += 1
            if args.guard and snap is not None and "tri" in losses and retries < 5:
                recent.append(losses["tri"].item() / max(args.w_tri, 1e-9))
                if fake and retries == 0:
                    recent[-1] = MARGIN
                win = min(100, steps_per_epoch)
                if len(recent) >= win and sum(recent[-win:]) / win > 0.9 * MARGIN:
                    collapsed = True
                    break
        if collapsed:  # back to the last healthy weights, other batches
            retries += 1
            model.load_state_dict(snap["model"])
            opt.load_state_dict(snap["opt"])
            scaler.load_state_dict(snap["scaler"])
            sampler.rng = np.random.default_rng(args.seed + 7919 * retries)
            if gs is not None:
                gs.rng = np.random.default_rng(args.seed + 7919 * retries + 1)
            step = epoch * steps_per_epoch
            msg = {"event": "collapse_rollback", "epoch": epoch + 1, "after_steps": n, "retry": retries}
            with open(log_path, "a") as fh:
                fh.write(json.dumps(msg) + "\n")
            print(f"[train:{tag}] GUARD: triplet term at its margin in epoch {epoch + 1} after {n} steps; "
                  f"rolled back to the end of epoch {epoch} (retry {retries})", flush=True)
            continue
        rec = {"epoch": epoch + 1, "lr": lr, "sec": time.time() - t0, **{k: v / n for k, v in sums.items()}}
        if retries:
            rec["guard_rollbacks"] = retries
        if args.guard and "tri" in sums and (sums["tri"] / n) / max(args.w_tri, 1e-9) < healthy * MARGIN:   # a healthy epoch
            import copy
            snap = {"model": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
                    "opt": copy.deepcopy(opt.state_dict()), "scaler": copy.deepcopy(scaler.state_dict())}
        if cam_null is not None:
            rec["cam_sig"] = cam_null.last_norm
        with open(log_path, "a") as fh:
            fh.write(json.dumps(rec) + "\n")
        print(f"[train:{tag}] epoch {epoch + 1}/{args.epochs} " + " ".join(f"{k} {v:.3f}" for k, v in rec.items() if k not in ("epoch",)))
        if (epoch + 1) % 10 == 0 and epoch + 1 < args.epochs:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "epoch": epoch + 1}, ckpt_path + ".partial")
        epoch += 1
        if args.stop_after and epoch >= args.stop_after:
            print(f"[train:{tag}] STOPPED after epoch {epoch}: tri {rec.get('tri', 0):.3f} dmean {rec.get('dmean', 0):.3f} "
                  f"inv {rec.get('inv', 0):.3f} collapsed {int(rec.get('dmean', 1) < 0.1)}", flush=True)
            return rec

    torch.save({"model": model.state_dict(), "args": vars(args), "num_classes": n_cls}, ckpt_path)
    if os.path.exists(ckpt_path + ".partial"):
        os.remove(ckpt_path + ".partial")

    # ---------------------------------------------------------------- evaluation
    tg = None
    tf = args.teacher_feats or os.path.join(args.out, "teacher_features_market.pt")
    if use_teacher and os.path.exists(tf):
        tg = torch.load(tf)["gallery_feat"].numpy()
    res = {"tag": tag, "variant": args.variant, "arch": args.arch, "epochs": args.epochs, "guard_rollbacks": retries,
           "params_M": count_params(model.vit) + (count_params(model.scorer) if model.scorer is not None else 0)}
    x1 = torch.rand(1, 3, 256, 128, device="cpu")
    cpu_model = build_student(args.arch, n_cls, args.layer, teacher_dim=1280 if use_teacher else 0, pretrained=False,
                              scorer=(args.variant == "kdprune"))
    cpu_model.load_state_dict(model.state_dict())
    cpu_model.eval()
    crit = "scorer" if args.variant == "kdprune" else "random"
    res["gflops"] = {str(k): gflops(lambda z, k=k: cpu_model(z, k, crit if k < 1 else "none"), x1) for k in args.keeps}
    keeps = args.keeps if prune else [1.0]
    print(f"[train:{tag}] evaluating" + (f" ({crit} pruning)" if prune else ""))
    pre = photo_norm if args.pnorm else None
    res["eval"] = evaluate_student(model, query, gallery, device, keeps, crit, tg, pre=pre)
    if args.variant != "randprune":  # same weights, tokens dropped at random at test time: does the criterion matter?
        print(f"[train:{tag}] control: random token dropping at test time")
        res["eval_random_drop"] = evaluate_student(model, query, gallery, device, [k for k in args.keeps if k < 1], "random", None, pre=pre)
    with open(os.path.join(args.out, f"train_{tag}.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    print(f"[train:{tag}] done -> {ckpt_path}")
    return res


if __name__ == "__main__":
    main()
