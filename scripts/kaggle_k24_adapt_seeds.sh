# Eleventh batch (1 Dec). E21 with the frozen setting, more seeds and one ablation. Nothing is tuned here.
#   k24.sh            seeds 2 and 3 of the merge, both targets (CUHK03 first, then Market-1501), calibrated clusters;
#                     then, on CUHK03, the same adaptation started from the MSMT17 specialist alone and from CLIP
#                     (is the merge needed as the starting point?)
# Frozen: all unlabelled train-split images, 3 rounds, 4 epochs per round, k1 30, k2 6, eps 0.5, at least 4 images per cluster.
. $WORK/kx.sh
R=3; E=4
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }   # the healthy CUHK-SYSU model of each seed
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
# go <gpu> <target: c3|mk> <seed> <name> <start: merge|ms> [flags of reid_pilot.adapt]
go() {
  local g=$1 tgt=$2 S=$3 name=$4 start=$5 D TT own cur o r mixes=(); shift 5
  case $tgt in
    c3) D="--data $CUHK/detected --cache /tmp/reid_cache_c3"; TT="--mix_targets cuhk03-detected --dcc none"; own=$(p ma vcgp $S);;
    mk) D="--data $MARKET --cache $CACHE"; TT="--mix_targets market --dcc none"; own=$(p c3 vcgp $S);;
  esac
  o=$X/ad2_${name}; mkdir -p $o/start
  case $start in
    merge) r="ms+$own+$(cs $S)";;      # the three-site merge (the method)
    ms)    r="ms";;                     # the public MSMT17 specialist alone
    clip)  r="$INIT";;                  # the common starting point of all sites (CLIP, no ReID training)
  esac
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=$r" $(echo $TT | cut -d' ' -f1-2) --mix_save $o/start 2>&1 | grep -v Warn > $L/ad2_${name}_start.log
  cur=$o/start/m.pt
  [ -f $cur ] || { echo "no start model for $name"; tail -n 3 $L/ad2_${name}_start.log; return; }
  mixes+=("${name}_start=$cur")
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz "$@" 2>&1 | grep --line-buffered -v Warn > $L/ad2_${name}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/ad2_${name}_c$r.log | sed -E "s/^\[adapt\]/[adapt $name r$r]/" | cut -c1-200
    CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/ad2_${name}_t$r.log
    cur=$o/r$r/${M}_s$S.pt
    mixes+=("${name}_r$r=$cur")
    echo "round $r of $name $(date +%H:%M:%S) :: test, plain cosine$(grep -h 'keep 1.00' $L/ad2_${name}_t$r.log | cut -c18-45) :: $(grep -h 'epoch' $L/ad2_${name}_t$r.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-90)"
  done
  dcc $g ad2_${name}_eval $TT --mix "${mixes[@]}"
  rm -f $o/r1/*.pt $o/r2/*.pt $o/start/m.pt        # keep the final model only (output space)
}
# space: models of dropped experiments and of earlier rounds (their numbers are in the logs)
rm -f $X/ma_dccm_s1/*.pt $X/ma_dccms_s1/*.pt $X/ad_cal/r[12]/*.pt $X/ad_raw/r[12]/*.pt $X/admk_cal_s1/r[12]/*.pt $X/admk_raw_s1/r[12]/*.pt
du -sh $WORK | cut -f1
( go 0 c3 2 c3_s2 merge --calib full --eps 0.5
  go 0 mk 2 mk_s2 merge --calib full --eps 0.5 ) &
( go 1 c3 3 c3_s3 merge --calib full --eps 0.5
  go 1 mk 3 mk_s3 merge --calib full --eps 0.5 ) &
wait
( go 0 c3 1 c3_ms_start ms --calib full --eps 0.5 ) &
( go 1 c3 1 c3_clip_start clip --calib full --eps 0.5 ) &
wait
pack e13_k24.tgz; echo "ALL_DONE24 $(date +%H:%M:%S)"
