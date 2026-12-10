# k36 (evaluation only): TWO unlabelled sites join. The adapted models of k33 (CUHK03-NP and Market-1501, each adapted from the
# two-site merge without labels) are averaged with the two labelled site models, equal weights (four models). There is no
# unseen target left for this model, so it is scored on the test splits of the two joining sites (member sites, not unseen).
# Written before any of its results; descriptive, no rule.
. $WORK/kx.sh
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1); IN=$(dirname $(dirname $A))
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }
dccm() {
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc --dcc none "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
both() {
  local g=$1 S=$2 UC UM
  UC=$X/j_mk_s$S/r3/${M}_s$S.pt; UM=$X/j_c3_s$S/r3/${M}_s$S.pt
  [ -s $UC ] && [ -s $UM ] || { echo "adapted models of seed $S missing"; return; }
  dccm $g both_s${S}_mk --mix_targets market --mix "both=ms+$(cs $S)+$UC+$UM"
  dccm $g both_s${S}_c3 --mix_targets cuhk03-detected --mix "both=ms+$(cs $S)+$UC+$UM"
}
( both 0 1; both 0 3 ) &
( both 1 2 ) &
wait
pack t36_all.tgz; echo "ALL_DONE36 $(date +%H:%M:%S)"
