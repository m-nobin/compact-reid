# Seventh batch (1 Dec). Evaluation only, no site is trained. Specialists come from the saved output of 30 Nov.
# E16, deep camera calibration: per-camera token statistics from the 3,000 unlabelled calibration images are removed
# inside the network (after the patch embedding and after every block), not only on the final feature.
#   k20.sh dev              all variants on the development target (CUHK03), four merges and two single models
#   k20.sh confirm "<v>"    the variant(s) frozen after the development run, once on Market-1501, plus seeds 2-3 on CUHK03
. $WORK/kx.sh
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }   # the healthy CUHK-SYSU model of each seed
python - <<PY   # build the train-split caches once, before two processes ask for them at the same time
from reid_pilot.data import prepare_dataset
prepare_dataset("$CUHK/detected", "$CACHE", "cuhk03d_site", splits=("train",))
prepare_dataset("$MARKET", "$CACHE", "market")
PY
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | cut -c1-210
}
TD="--mix_targets cuhk03-detected --dcc_src market"; TM="--mix_targets market --dcc_src cuhk03-detected"
if [ "$1" = dev ]; then
  VAR="pos:all:m:1 pos:all:ms:1 ch:all:m:1 ch:all:ms:1 pos:0:m:1 pos:0-4:m:1 pos:5-8:m:1 pos:9-12:m:1 pos:12:m:1 pos:all:m:0.5 pos:all:m:1:src"
  ( dcc 0 dcc_dev_a $TD --dcc $VAR --mix "plain2=ms+$(p ma plain 1)" "ms=ms" "home=$(p c3 plain 1)" ) &
  ( dcc 1 dcc_dev_b $TD --dcc $VAR --mix "full3=ms+$(p ma vcgp 1)+$(cs 1)" "plain3=ms+$(p ma plain 1)+$(cs 1)" ) &
  wait
  pack e13_k20a.tgz; echo "ALL_DONE20A $(date +%H:%M:%S)"
else
  VAR="$2"
  ( dcc 0 dcc_mk_a $TM --dcc $VAR --mix "plain2=ms+$(p c3 plain 1)" "plain3=ms+$(p c3 plain 1)+$(cs 1)" "full3s1=ms+$(p c3 vcgp 1)+$(cs 1)" "home=$(p ma plain 1)" ) &
  ( dcc 1 dcc_mk_b $TM --dcc $VAR --mix "full3s2=ms+$(p c3 vcgp 2)+$(cs 2)" "full3s3=ms+$(p c3 vcgp 3)+$(cs 3)"
    dcc 1 dcc_dev_c $TD --dcc $VAR --mix "full3s2=ms+$(p ma vcgp 2)+$(cs 2)" "full3s3=ms+$(p ma vcgp 3)+$(cs 3)" ) &
  wait
  pack e13_k20b.tgz; echo "ALL_DONE20B $(date +%H:%M:%S)"
fi
