# Sixth batch (30 Nov, late). A short session: no site is retrained except two ablations of the frozen setting.
# The specialists come from the saved output of the earlier session, attached as an input of the notebook.
# GPU 0: CUHK03 features of three-site and two-site merges (own Market specialist plain / frozen setting, seeds 1-3) and of the
#        CUHK03 specialist at home; then ablation "vcgp0" (frozen setting without the camera-aware triplet).
# GPU 1: Market features of three-site merges (CUHK03 specialist plain / frozen setting, seeds 2-3) and of the Market specialist
#        at home; then ablation "vcamp" (one random camera per image, no groups, no camera-aware triplet).
# The calibration itself (camera statistics, cohort normalisation, re-ranking) is run offline on these features with the
# setting that was frozen before, so no number on Market is used for any choice.
. $WORK/kx.sh
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }   # the healthy CUHK-SYSU model of each seed
F=$WORK/feats19; TD="--mix_targets cuhk03-detected"; TM="--mix_targets market"
abl() {  # abl <gpu> <tag> [train flags]: Market site seed 1, merged with MSMT17, development target
  local g=$1 t=$2; shift 2
  spec $g ma 1 $t "$@" --keeps 1.0
  mix $g ma_${t}_s1 --mix "own=$X/ma_${t}_s1/${M}_s1.pt" "ms+own=ms+$X/ma_${t}_s1/${M}_s1.pt" $TD
}
( mix 0 d19_c3 $TD --mix_dump $F --mix "f3s1=ms+$(p ma vcgp 1)+$(cs 1)" "f3s2=ms+$(p ma vcgp 2)+$(cs 2)" "f3s3=ms+$(p ma vcgp 3)+$(cs 3)" \
      "p3s1=ms+$(p ma plain 1)+$(cs 1)" "p3s3=ms+$(p ma plain 3)+$(cs 3)" "f2s2=ms+$(p ma vcgp 2)" "f2s3=ms+$(p ma vcgp 3)" "p2s3=ms+$(p ma plain 3)" "home=$(p c3 plain 1)"
  ( cd $WORK && tar cf feats19_c3.tar feats19/cuhk03* && echo "packed feats19_c3.tar $(du -h feats19_c3.tar | cut -f1)" )
  abl 0 vcgp0 --vcam_groups 4 --pnorm
) &
( mix 1 d19_ma $TM --mix_dump $F --mix "f3s2=ms+$(p c3 vcgp 2)+$(cs 2)" "f3s3=ms+$(p c3 vcgp 3)+$(cs 3)" "home=$(p ma plain 1)" "p3s2=ms+$(p c3 plain 2)+$(cs 2)" "p3s3=ms+$(p c3 plain 3)+$(cs 3)"
  ( cd $WORK && tar cf feats19_ma1.tar feats19/market__f3s2.npz feats19/market__f3s3.npz feats19/market__home.npz && tar cf feats19_ma2.tar feats19/market__p3s2.npz feats19/market__p3s3.npz && echo "packed feats19_ma1.tar $(du -h feats19_ma1.tar | cut -f1) feats19_ma2.tar $(du -h feats19_ma2.tar | cut -f1)" )
  abl 1 vcamp --aug_vcam 1.0 --pnorm
) &
wait
pack e13_k19.tgz
echo "ALL_DONE19 $(date +%H:%M:%S)"
