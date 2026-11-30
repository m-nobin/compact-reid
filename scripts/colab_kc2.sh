# Replication of the site-calibration result (rule C) on new seeds. One GPU.
# Per seed: a CUHK03 specialist and a CUHK-SYSU specialist, then stage e12 on both targets (every mix of the specialists
# that never saw the target; cross-camera scores and camera statistics from 3,000 unlabelled images).
# CUHK-SYSU is trained as in seed 1 (plain triplet, collapse guard). If it still ends collapsed, it is trained again with the
# scale-normalised triplet and that model is used; the log line says so.
. $WORK/kx.sh
healthy() { grep -h 'epoch' $L/$1.log | tail -n 1 | grep -q -E 'tri 0\.[01]'; }   # last epoch's triplet term under 0.2
for s in ${SEEDS:-2 3}; do
  [ -f $X/c3_plain_s$s/${M}_s$s.pt ] || spec 0 c3 $s plain --keeps 1.0
  tag=plain
  [ -f $X/cs_plain_s$s/${M}_s$s.pt ] || spec 0 cs $s plain --keeps 1.0
  if ! healthy cs_plain_s$s; then
    echo "cuhk-sysu seed $s ended collapsed with the plain triplet ($(grep -c GUARD $L/cs_plain_s$s.log) rollbacks); training it again with the scale-normalised triplet"
    tag=sn
    [ -f $X/cs_sn_s$s/${M}_s$s.pt ] || spec 0 cs $s sn --tri sn --keeps 1.0
  fi
  mkdir -p $X/e12_s$s
  CUDA_VISIBLE_DEVICES=0 $V --out $X/e12_s$s --ckpt_extra $X/c3_plain_s$s/${M}_s$s.pt --ckpt_extra2 $X/cs_${tag}_s$s/${M}_s$s.pt --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_s$s.log
  echo "== e12 seed $s (cuhk-sysu: $tag) $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_s$s.log | cut -c1-420
  pack e14_fed.tgz
done
echo "ALL_DONE_C2 $(date +%H:%M:%S)"
