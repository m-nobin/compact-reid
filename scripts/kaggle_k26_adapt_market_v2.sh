# Thirteenth batch (1 Dec). E22 on the confirmation target: ONE run of the variant frozen on CUHK03 (a second look at Market).
#   k26.sh <variant: A|B|C> [seed, default 1]
#     A  eps 0.4            B  frozen local-training setting for the training on clusters            C  both
# Calibrated clusters, all 12,936 unlabelled train-split images, 3 rounds x 4 epochs. No Market label is read before the test.
. $WORK/kx.sh
R=3; E=4; VAR=${1:-A}; S=${2:-1}
case $VAR in
  A) EPS=0.4; XF="";;
  B) EPS=0.5; XF="--vcam_groups 4 --cam_tri 1 --pnorm";;
  C) EPS=0.4; XF="--vcam_groups 4 --cam_tri 1 --pnorm";;
  ctl) EPS=0.5; XF="";;      # no Market run: only the CUHK03 controls below, one per GPU
  *) echo "variant A, B, C or ctl"; exit 1;;
esac
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN | variant $VAR: eps $EPS, train flags '$XF', seed $S"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }
TM="--mix_targets market --dcc none"
MK="--data $MARKET --cache $CACHE"
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
go() {  # go <gpu> <name>
  local g=$1 name=$2 o=$X/ad4_$2 cur r mixes=()
  mkdir -p $o/start
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=ms+$(p c3 vcgp $S)+$(cs $S)" --mix_targets market --mix_save $o/start 2>&1 | grep -v Warn > $L/ad4_${name}_start.log
  cur=$o/start/m.pt
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $MK --name market --out $o/labels_r$r.npz --calib full --eps $EPS 2>&1 | grep --line-buffered -v Warn > $L/ad4_${name}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/ad4_${name}_c$r.log | sed -E "s/^\[adapt\]/[adapt $name r$r]/" | cut -c1-200
    CUDA_VISIBLE_DEVICES=$g $T $MK --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r $XF 2>&1 | grep --line-buffered -v Warn > $L/ad4_${name}_t$r.log
    cur=$o/r$r/${M}_s$S.pt
    mixes+=("${name}_r$r=$cur")
    echo "round $r of $name $(date +%H:%M:%S) :: test (the training script's own read-out)$(grep -h 'keep 1.00' $L/ad4_${name}_t$r.log | cut -c18-45)"
  done
  dcc $g ad4_${name}_eval $TM --mix "${mixes[@]}"
  rm -f $o/r1/*.pt $o/r2/*.pt $o/start/m.pt
}
# On the other GPU, nothing new: the plain-cluster control of E21 on CUHK03 for seeds 2 and 3 (seed 1 exists),
# so that the margin of the calibrated clusters is a three-seed number on the development target.
ctl() {  # ctl <gpu> <seed>
  local g=$1 s=$2 o=$X/ad5_c3_raw_s$2 cur r mixes=() D="--data $CUHK/detected --cache /tmp/reid_cache_c3"
  mkdir -p $o/start
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=ms+$(p ma vcgp $s)+$(cs $s)" --mix_targets cuhk03-detected --mix_save $o/start 2>&1 | grep -v Warn > $L/ad5_c3_raw_s${s}_start.log
  cur=$o/start/m.pt
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz --calib none --eps 0.5 2>&1 | grep --line-buffered -v Warn > $L/ad5_c3_raw_s${s}_c$r.log
    CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $s --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/ad5_c3_raw_s${s}_t$r.log
    cur=$o/r$r/${M}_s$s.pt
    mixes+=("c3_raw_s${s}_r$r=$cur")
  done
  dcc $g ad5_c3_raw_s${s}_eval --mix_targets cuhk03-detected --dcc none --mix "${mixes[@]}"
  rm -f $o/r1/*.pt $o/r2/*.pt $o/start/m.pt
}
if [ $VAR = ctl ]; then
  ( ctl 0 2 ) &
  ( ctl 1 3 ) &
else
  ( go 0 mk_${VAR}_s$S ) &
  ( ctl 1 2; ctl 1 3 ) &
fi
wait
pack e13_k26.tgz; echo "ALL_DONE26 $(date +%H:%M:%S)"
