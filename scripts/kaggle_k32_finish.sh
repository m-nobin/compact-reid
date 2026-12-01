# Finishing the two open items (plans and rules fixed before any of these results).
# (a) CA-Jaccard on top of our calibrated distance (eps 0.4, calib full), the rest as E21. Seed 1 on CUHK03-NP was already
#     run (76.6, seen before this rule); here seeds 2-3 on CUHK03-NP and seeds 1-3 on Market-1501.
#     Rule: the combination is called better only if its three-seed mean (frozen calibrated read-out, round 3) is >= 1.0 mAP
#     above BOTH CA-Jaccard alone (73.4 / 86.1) and ours alone (72.2 / 85.8) on BOTH targets, and higher than each in at
#     least 2 of 3 seeds on each target.
# (b) FedAvg round 5 global model read out with the same transductive per-camera normalisation (+CCN) that E14 reported for
#     the one-shot merge of the same two sites (61.9 plain, 73.0 +CCN on Market-1501). Descriptive.
. $WORK/kx.sh
R=3; E=4
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }
dcc() {
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
# ad <gpu> <c3|mk> <seed> <name> [flags of reid_pilot.adapt]   (start = the three-site merge of that seed)
ad() {
  local g=$1 tgt=$2 S=$3 name=$4 D TT own cur o r mixes=() dg=""; shift 4
  case $tgt in
    c3) D="--data $CUHK/detected --cache /tmp/reid_cache_c3"; TT="--mix_targets cuhk03-detected --dcc none"; own=$(p ma vcgp $S); dg="--diag";;
    mk) D="--data $MARKET --cache $CACHE"; TT="--mix_targets market --dcc none"; own=$(p c3 vcgp $S);;
  esac
  o=$X/t2_${name}
  if [ -f $o/r$R/${M}_s$S.pt ] && [ -f $X/t2_${name}_eval/v2_results.json ]; then echo "skip $name (done)"; return; fi
  mkdir -p $o/start
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=ms+$own+$(cs $S)" $(echo $TT | cut -d' ' -f1-2) --mix_save $o/start 2>&1 | grep -v Warn > $L/t2_${name}_start.log
  cur=$o/start/m.pt
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz $dg "$@" 2>&1 | grep --line-buffered -v Warn > $L/t2_${name}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/t2_${name}_c$r.log | sed -E "s/^\[adapt\]/[adapt $name r$r]/" | cut -c1-330
    CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/t2_${name}_t$r.log
    cur=$o/r$r/${M}_s$S.pt
    mixes+=("${name}_r$r=$cur")
    echo "round $r of $name $(date +%H:%M:%S) ::$(grep -h 'keep 1.00' $L/t2_${name}_t$r.log | cut -c18-45)"
  done
  dcc $g t2_${name}_eval $TT --mix "${mixes[@]}"
  rm -f $o/start/m.pt          # the start merge is rebuilt in seconds; every round's model is kept
}

FA=$X/fa_r5; mkdir -p $FA
[ -f $FA/r5.pt ] || X=$X python - <<'PY'
import kagglehub, shutil, os, glob
p = kagglehub.notebook_output_download("mnobinur/notebookf87697b47c/versions/4", path="e13/fedavg2/mk2/r5.pt")
print("FETCHED", p)
f = p if os.path.isfile(p) else glob.glob(os.path.join(p, "**", "r5.pt"), recursive=True)[0]
shutil.copy(f, os.environ["X"] + "/fa_r5/r5.pt")
PY
ls -la $FA
CAJC="--dist cajaccard --calib full --eps 0.4"
( mkdir -p $X/fa_r5_ccn
  CUDA_VISIBLE_DEVICES=0 $V --out $X/fa_r5_ccn --stages mix --mix "fedavg_r5=$FA/r5.pt" --mix_targets market 2>&1 | grep -v Warn > $L/fa_r5_ccn.log
  echo "== fedavg r5 +CCN $(date +%H:%M:%S)"; grep -E "^  [a-z]|Error" $L/fa_r5_ccn.log | sed -E 's/ +/ /g' | cut -c1-140
  ad 0 c3 2 c3_caj_oncal_s2 $CAJC; ad 0 c3 3 c3_caj_oncal_s3 $CAJC; pack t32_mid0.tgz
  ad 0 mk 1 mk_caj_oncal_s1 $CAJC; pack t32_mid0.tgz ) &
( ad 1 mk 2 mk_caj_oncal_s2 $CAJC; pack t32_mid1.tgz
  ad 1 mk 3 mk_caj_oncal_s3 $CAJC; pack t32_mid1.tgz ) &
wait
pack t32_all.tgz; echo "ALL_DONE32 $(date +%H:%M:%S)"
