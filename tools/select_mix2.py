"""Rule C for the site-calibrated merge (frozen on 30 Nov 2026 after seed 1, before seeds 2 and 3 were run).

Rule C: among all mixes of the specialists that never saw the new site, take the one with the highest cross-camera
reciprocity on the unlabelled calibration images of that site; then normalise features per camera with statistics from
the same images. No identity label and no test image is used.

Usage: python tools/select_mix2.py <v2_results.json> [...]"""
import json
import sys


def rule_c(rows):
    return max(rows, key=lambda r: r["cal_xrecip"])


if __name__ == "__main__":
    tot = {"C": [], "C+cam": [], "equal": [], "equal+cam": [], "A": [], "oracle": []}
    for path in sys.argv[1:]:
        e12 = json.load(open(path)).get("e12", {})
        for tgt, d in e12.items():
            rows = d["mixes"]
            if "cal_xrecip" not in rows[0]:
                continue
            c, u = rule_c(rows), d["uniform"]
            a, o = min(rows, key=lambda r: r["cal_cam_knn"]), d["oracle_not_usable"]
            print(f"{path} | {tgt}: rule C w={c['w']} mAP {c['mAP']:.1f} R1 {c['R1']:.1f} (+camera stats {c['mAP_ccn_cal']:.1f} / {c['R1_ccn_cal']:.1f}) | "
                  f"equal {u['mAP']:.1f} / {u['R1']:.1f} (+camera stats {u['mAP_ccn_cal']:.1f} / {u['R1_ccn_cal']:.1f}) | "
                  f"rule A {a['mAP']:.1f} | best on test {o['mAP']:.1f} w={o['w']}")
            for k, v in (("C", c["mAP"]), ("C+cam", c["mAP_ccn_cal"]), ("equal", u["mAP"]), ("equal+cam", u["mAP_ccn_cal"]), ("A", a["mAP"]), ("oracle", o["mAP"])):
                tot[k].append(v)
    if tot["C"]:
        print("mean over", len(tot["C"]), "target-seed pairs: " + " | ".join(f"{k} {sum(v) / len(v):.2f}" for k, v in tot.items()))
