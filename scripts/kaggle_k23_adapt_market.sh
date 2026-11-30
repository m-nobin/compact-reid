# Tenth batch (1 Dec). E21 on the confirmation target, ONE run with the setting frozen on CUHK03:
#   k23.sh <rounds> <epochs per round> [seed of the merge, default 1]
# Start: the three-site merge for Market-1501 (MSMT17 + CUHK03 + CUHK-SYSU specialists of that seed, frozen local training).
# GPU 0: calibrated clusters (the method). GPU 1: plain clusters (control). All 12,936 train-split images of Market-1501
# are used WITHOUT labels; the DIAGNOSTIC part of the [adapt] lines is switched off on this target.
. $WORK/kx.sh
R=${1:-3}; E=${2:-4}; S=${3:-1}
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }   # the healthy CUHK-SYSU model of each seed
TM="--mix_targets market --dcc none"
MK="--data $MARKET --cache $CACHE"
MG=$X/merged_mk_s$S; mkdir -p $MG
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
adapt() {  # adapt <gpu> <tag> [flags of reid_pilot.adapt]
  local g=$1 tag=$2 cur=$MG/full3.pt o=$X/admk_$2_s$S r mixes=(); shift 2
  mkdir -p $o
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $MK --name market --out $o/labels_r$r.npz "$@" 2>&1 | grep --line-buffered -v Warn > $L/admk_${tag}_s${S}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/admk_${tag}_s${S}_c$r.log | sed -E "s/^\[adapt\]/[adapt $tag r$r]/" | cut -c1-200
    CUDA_VISIBLE_DEVICES=$g $T $MK --warmup_epochs 1 --epochs $E --seed 1 --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/admk_${tag}_s${S}_t$r.log
    cur=$o/r$r/${M}_s1.pt
    mixes+=("${tag}_r$r=$cur")
    echo "round $r of $tag $(date +%H:%M:%S) :: test, plain cosine$(grep -h 'keep 1.00' $L/admk_${tag}_s${S}_t$r.log | cut -c18-45) :: $(grep -h 'epoch' $L/admk_${tag}_s${S}_t$r.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-90)"
  done
  dcc $g admk_${tag}_s${S}_eval $TM --mix "start=$MG/full3.pt" "${mixes[@]}"
}
CUDA_VISIBLE_DEVICES=0 $V --out $X/mk_merged_mk_s$S --stages mix --mix "full3=ms+$(p c3 vcgp $S)+$(cs $S)" --mix_targets market --mix_save $MG 2>&1 | grep -v Warn > $L/mk_merged_mk_s$S.log
ls $MG | tr '\n' ' '; echo
( adapt 0 cal --calib full --eps ${EPS:-0.5} ) &
( adapt 1 raw --calib none --eps ${EPS:-0.5} ) &
wait
pack e13_k23.tgz; echo "ALL_DONE23 $(date +%H:%M:%S)"
