# Tasks 2a, 3 and 4 on Kaggle (two T4s). Plans and pass rules fixed before any result.
#   GPU 0: task 3 (why the merge works, seed 1, both targets)
#          then task 4: E21 re-run with the frozen setting (seed 1, both targets), token pruning of the adapted model
#          (scorer taught by its own attention, 8 label-free epochs), read-outs at 100/50/35% tokens + CPU latency
#          then a second baseline for 2a: camera statistics only before the clustering (seed 1, both targets)
#   GPU 1: task 2a: CA-Jaccard (Chen et al., CVPR 2024, authors' Market-1501 setting: eps 0.4, k1_intra 5, k1_inter 20,
#          k2_intra 2, k2_inter 4) in place of our calibrated distance; everything else as E21; seeds 1-3, both targets;
#          then two single-seed CUHK03 checks: CA-Jaccard at our eps 0.5, and CA-Jaccard on top of our calibrated distance.
# Pass rules:
#   2a  ours is called better than CA-Jaccard only if its three-seed mean (frozen calibrated read-out) is >= 1.0 mAP higher
#       on BOTH targets and higher in at least 2 of 3 seeds on each; otherwise the result is reported as comparable/worse.
#   4   pruning holds after adaptation if 50% tokens (queries pruned, calibrated read-out) is within 2.0 mAP of the same
#       student at 100% on both targets.
#   3   descriptive, no rule.
# No target identity label is read except to score the test split (and the --diag line of the CUHK03 clustering).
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
# prune <gpu> <c3|mk> <name of an ad run> <seed>
prune() {
  local g=$1 tgt=$2 n=$3 S=$4 D tg o=$X/t4_$3
  case $tgt in
    c3) D="--data $CUHK/detected --cache /tmp/reid_cache_c3"; tg=cuhk03-detected;;
    mk) D="--data $MARKET --cache $CACHE"; tg=market;;
  esac
  mkdir -p $o
  if [ ! -f $o/prune_eval.json ]; then
    python - > $L/t4_${n}_conv.log 2>&1 <<PY
import torch
from reid_pilot.v2 import load_any
m = load_any("$X/t2_$n/r$R/${M}_s$S.pt", torch.device("cpu"))
torch.save({"image_encoder." + k: v.cpu() for k, v in m.state_dict().items() if k not in ("mean", "std")}, "$o/adapted_teacher.pth")
print("CONV_OK")
PY
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.train --variant kdprune --relev attn --arch inherit12 --kd_only --lr 0.001 --warmup_epochs 1 --epochs 8 --seed $S $D --ckpt $o/adapted_teacher.pth --out $o 2>&1 | grep --line-buffered -v Warn > $L/t4_${n}_train.log
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.prune_eval --dir $o --target $tg --market $MARKET --cuhk $CUHK --cache $CACHE --latency 2>&1 | grep --line-buffered -v Warn > $L/t4_${n}_eval.log
  fi
  echo "== task 4 $n $(date +%H:%M:%S)"; grep -h "prune-eval\|Error" $L/t4_${n}_eval.log | cut -c1-300
}
# anl <gpu> <c3|mk>
anl() {
  local g=$1 tgt=$2 mix tg
  case $tgt in
    c3) mix="a3=ms+$(p ma vcgp 1)+$(cs 1)"; tg=cuhk03-detected;;
    mk) mix="a3=ms+$(p c3 vcgp 1)+$(cs 1)"; tg=market;;
  esac
  mkdir -p $X/t3_$tgt
  CUDA_VISIBLE_DEVICES=$g $V --out $X/t3_$tgt --stages anl --mix "$mix" --mix_targets $tg 2>&1 | grep --line-buffered -v Warn > $L/t3_$tgt.log
  echo "== task 3 $tgt $(date +%H:%M:%S)"; grep -E "^\[anl\]|^  A |mAP|Error" $L/t3_$tgt.log | sed -E 's/ +/ /g' | cut -c1-190
}
CAJ="--dist cajaccard --calib none --eps 0.4"
( anl 0 c3; anl 0 mk; pack t27_mid.tgz
  ad 0 c3 1 c3_method_s1 --calib full --eps 0.5; prune 0 c3 c3_method_s1 1
  ad 0 mk 1 mk_method_s1 --calib full --eps 0.5; prune 0 mk mk_method_s1 1; pack t27_mid.tgz
  ad 0 c3 1 c3_camonly_s1 --calib cam --eps 0.5
  ad 0 mk 1 mk_camonly_s1 --calib cam --eps 0.5 ) &
( for s in 1 2 3; do ad 1 c3 $s c3_caj_s$s $CAJ; done; pack t27_mid1.tgz
  for s in 1 2 3; do ad 1 mk $s mk_caj_s$s $CAJ; done; pack t27_mid1.tgz
  ad 1 c3 1 c3_caj_eps05_s1 --dist cajaccard --calib none --eps 0.5
  ad 1 c3 1 c3_caj_oncal_s1 --dist cajaccard --calib full --eps 0.4 ) &
wait
pack t27_all.tgz; echo "ALL_DONE27 $(date +%H:%M:%S)"
