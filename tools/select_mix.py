"""Apply the merge-weight rules to the mixes saved by stage e12 (no test labels are read to choose).
Rule A (fixed before seeds 1-2): the mix with the lowest camera bias on the unlabelled calibration images.
Rule B (fixed after seeds 1-2, before seeds 3-4): among the mixes whose camera bias is within two standard
errors of the lowest, the mix closest to equal weights (largest entropy); ties go to the lower bias."""
import json, math, sys

def entropy(w):
    return -sum(x * math.log(x) for x in w if x > 0)

def rule_a(rows):
    return min(rows, key=lambda r: r["cal_cam_knn"])

def rule_b(rows, n, z=2.0):
    lo = min(r["cal_cam_knn"] for r in rows) / 100.0
    band = 100.0 * (lo + z * math.sqrt(lo * (1 - lo) / n))
    ok = [r for r in rows if r["cal_cam_knn"] <= band]
    return max(ok, key=lambda r: (round(entropy(r["w"]), 6), -r["cal_cam_knn"]))

for path in sys.argv[1:]:
    for tgt, d in json.load(open(path))["e12"].items():
        a, b = rule_a(d["mixes"]), rule_b(d["mixes"], d["n_cal"])
        u, o = d["uniform"], d["oracle_not_usable"]
        print(f"{path} -> {tgt} {d['specialists']}\n"
              f"  rule A w={a['w']} mAP {a['mAP']:.1f} R1 {a['R1']:.1f} | rule B w={b['w']} mAP {b['mAP']:.1f} R1 {b['R1']:.1f} "
              f"(CCN {b.get('mAP_ccn', 0):.1f}/{b.get('R1_ccn', 0):.1f}) | equal weights mAP {u['mAP']:.1f} R1 {u['R1']:.1f} | "
              f"best on test, not usable: w={o['w']} mAP {o['mAP']:.1f}")
