# Twelfth batch (1 Dec). E22, development target CUHK03 only: three changes to the site adaptation of E21, seed 1.
#   A  eps 0.4 in the clustering (tighter clusters)
#   B  the frozen local-training setting of the method (virtual camera groups, camera-aware triplet, photometric
#      standardisation) in place of the plain recipe, so that a site adapts with the recipe every site trains with
#   C  both
# Reference: E21 on CUHK03, 71.1 / 72.5 plain cosine and 72.7 / 74.1 fully calibrated.
. $WORK/kx.sh
R=3; E=4
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }
TT="--mix_targets cuhk03-detected --dcc none"
D="--data $CUHK/detected --cache /tmp/reid_cache_c3"
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
ST=$X/ad3_start; mkdir -p $ST
CUDA_VISIBLE_DEVICES=0 $V --out $ST --stages mix --mix "m=ms+$(p ma vcgp 1)+$(p cs sn 1)" --mix_targets cuhk03-detected --mix_save $ST 2>&1 | grep -v Warn > $L/ad3_start.log
# go <gpu> <name> <eps> [train flags]
go() {
  local g=$1 name=$2 eps=$3 cur=$ST/m.pt o=$X/ad3_$2 r mixes=(); shift 3
  mkdir -p $o
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz --calib full --eps $eps --diag 2>&1 | grep --line-buffered -v Warn > $L/ad3_${name}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/ad3_${name}_c$r.log | sed -E "s/^\[adapt\]/[adapt $name r$r]/; s/ unlabelled images, 2 cameras, calibration full,//; s/DIAGNOSTIC \(labels read for this line only\): true identities 767,/DIAG/" | cut -c1-230
    CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed 1 --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r "$@" 2>&1 | grep --line-buffered -v Warn > $L/ad3_${name}_t$r.log
    cur=$o/r$r/${M}_s1.pt
    mixes+=("${name}_r$r=$cur")
    echo "round $r of $name $(date +%H:%M:%S) :: test, plain cosine$(grep -h 'keep 1.00' $L/ad3_${name}_t$r.log | cut -c18-45)"
  done
  dcc $g ad3_${name}_eval $TT --mix "${mixes[@]}"
  rm -f $o/r1/*.pt $o/r2/*.pt
}
( go 0 A 0.4
  go 0 C 0.4 --vcam_groups 4 --cam_tri 1 --pnorm ) &
( go 1 B 0.5 --vcam_groups 4 --cam_tri 1 --pnorm ) &
wait
pack e13_k25.tgz; echo "ALL_DONE25 $(date +%H:%M:%S)"
