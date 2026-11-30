# Colab chain after the first few-round setting. One GPU.
. $WORK/kx.sh
S=$X/cs_plain_s1/${M}_s1.pt; C=$X/c3_plain_s1/${M}_s1.pt
# 1. site calibration with a healthy CUHK-SYSU specialist: every mix, the cross-camera scores, camera statistics from calibration images
mkdir -p $X/e12_s1
CUDA_VISIBLE_DEVICES=0 $V --out $X/e12_s1 --ckpt_extra $C --ckpt_extra2 $S --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_s1.log
echo "== e12 seed 1 $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_s1.log | cut -c1-420
pack e14_fed.tgz
# 2. E14, the two settings where every site trains in every round (plain, as fixed in the plan)
JOBS="mk2 c32" bash $WORK/k11.sh
# 3. exploratory: later rounds keep the feature geometry of the merged model they start from (relational anchor)
RFLAGS="--anchor_rel 5" NSUF=_anc JOBS="mk2 c32" bash $WORK/k11.sh
echo "ALL_DONE_C1 $(date +%H:%M:%S)"
