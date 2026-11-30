# Eighth batch (1 Dec).
# E17, deep camera calibration in training: on the Market-1501 site the tokens of each camera in a batch are moved to the
#      statistics of the whole batch at every depth; at the new site the same is done with the statistics of the unlabelled
#      calibration images. Development target CUHK03. One seed, two forms (mean; mean and std).
# E18, reference: the same specialists used side by side (ensemble of score matrices) against their weight merge.
. $WORK/kx.sh
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
TD="--mix_targets cuhk03-detected"
python - <<PY
from reid_pilot.data import prepare_dataset
prepare_dataset("$CUHK/detected", "$CACHE", "cuhk03d_site", splits=("train",))
PY
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
ens() {  # ens <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages ens "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== ens $n $(date +%H:%M:%S)"
  grep -E "^\[ens\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: mAP.*//; s/ +/ /g' | cut -c1-110
}
one() {  # one <gpu> <tag> "<test-time variants>" [train flags]
  local g=$1 tag=$2 var=$3 c; shift 3
  spec $g ma 1 $tag --keeps 1.0 "$@"
  c=$X/ma_${tag}_s1/${M}_s1.pt
  dcc $g dccT_$tag $TD --dcc $var --mix "own=$c" "two=ms+$c" "three=ms+$c+$(p cs sn 1)"
}
( one 0 dccm "ch:all:m:1 ch:all:ms:1" --dcc_train ch:all:m ) &
( ens 1 ens_dev $TD --mix "full3=ms+$(p ma vcgp 1)+$(p cs sn 1)" "plain2=ms+$(p ma plain 1)" "plain1=$(p ma plain 1)"
  one 1 dccms "ch:all:ms:1 ch:all:m:1" --dcc_train ch:all:ms ) &
wait
pack e13_k21.tgz; echo "ALL_DONE21 $(date +%H:%M:%S)"
