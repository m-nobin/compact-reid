"""Diagnostic on the DEVELOPMENT target only (CUHK03 train split, labels read only to score pseudo-pairs):
how clean are label-free cross-camera pairs taken from the merged model, before and after site calibration?"""
import sys, os
import numpy as np, torch
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from calib_lab import cam_stats, ccn_apply
z = np.load(sys.argv[1])
tf, tc, tp = z["tf"].astype(np.float32), z["t_cams"], z["t_pids_diagnostic_only"]
print(len(tf), "train images,", len(np.unique(tp)), "ids, cams", np.unique(tc, return_counts=True))
def mutual(S, name):
    S = S.clone(); n = len(S)
    same_cam = torch.from_numpy(tc[:, None] == tc[None, :])
    X = S.masked_fill(same_cam, -9)                      # cross-camera only
    nn1 = X.argmax(1)
    mut = nn1[nn1] == torch.arange(n)
    idx = torch.nonzero(mut)[:, 0].numpy()
    ok = tp[idx] == tp[nn1[idx].numpy()]
    top1 = (tp == tp[nn1.numpy()]).mean()
    # ranked by score: precision at the most confident mutual pairs
    sc = X[idx, nn1[idx]].numpy(); order = np.argsort(-sc)
    pr = [ok[order[:int(len(order) * f)]].mean() for f in (0.25, 0.5, 0.75, 1.0)]
    print(f"{name:34s} cross-cam top-1 correct {top1*100:5.1f}% | mutual pairs: {len(idx)//2:5d} ({len(idx)/n*100:4.1f}% of images), precision {ok.mean()*100:5.1f}% | precision of the most confident 25/50/75/100%: " + " ".join(f"{p*100:5.1f}" for p in pr))
f0 = torch.from_numpy(tf); mutual(f0 @ f0.T, "raw")
st, glob = cam_stats(tf, tc); f1 = torch.from_numpy(ccn_apply(tf, tc, st, glob)); S1 = f1 @ f1.T
mutual(S1, "camera statistics")
# cross-camera cohort normalisation with the set itself as cohort (own entry left out)
k = 10; n = len(tf); S = S1.clone(); S.fill_diagonal_(-9)
cams = np.unique(tc); R = torch.stack([S[:, torch.from_numpy(np.nonzero(tc == c)[0])].topk(k, 1).values.mean(1) for c in cams], 1)
ci = torch.from_numpy(np.searchsorted(cams, tc))
Sn = S1 - 0.5 * (R[:, ci] + R[:, ci].T[ci].T if False else (R[torch.arange(n)[:, None], ci[None, :]] + R[torch.arange(n)[None, :], ci[:, None]]))
mutual(Sn, "camera statistics + cohort norm")
