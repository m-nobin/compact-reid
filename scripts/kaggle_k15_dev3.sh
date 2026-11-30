# Third development batch (target CUHK03-NP detected; Market-1501 site, seed 1).
# GPU 0: CUHK-SYSU specialist again, now with the collapse guard; three-site rules; site calibration; relational anchor.
# GPU 1: virtual camera groups, hard-identity (graph) sampling, stronger simulated-camera augmentation, head-first training.
. $WORK/kx.sh
TD="--mix_targets cuhk03-detected"
P=$X/ma_plain_s1/${M}_s1.pt
one() {  # gpu tag -- train flags
  local g=$1 tag=$2 c; shift 2
  spec $g ma 1 $tag "$@"
  c=$X/ma_${tag}_s1/${M}_s1.pt
  mix $g ma_${tag}_s1 --mix "own=$c" "ms+own=ms+$c" $TD
}
( # keep the collapsed run for the record, then train again with the guard
  if [ -d $X/cs_plain_s1 ] && [ ! -d $X/cs_collapsed_s1 ]; then mv $X/cs_plain_s1 $X/cs_collapsed_s1; mv $L/cs_plain_s1.log $L/cs_collapsed_s1.log; mv $X/lab3_dev $X/lab3_dev_collapsed; mv $X/e12_s1 $X/e12_s1_collapsed; fi
  spec 0 cs 1 plain --keeps 1.0
  grep -h GUARD $L/cs_plain_s1.log | cut -c1-150
  S=$X/cs_plain_s1/${M}_s1.pt
  mix 0 lab3_dev $TD --mix "m3 x1.0=ms+$P+$S" "m3 x0.8=ms+$P+$S@0.8" "m3 x1.22=ms+$P+$S@1.22" "m3 x1.5=ms+$P+$S@1.5" \
      "m3 norm0.6=ms+$P+$S@norm:0.6" "m3 norm0.7=ms+$P+$S@norm:0.7" "m3 norm0.8=ms+$P+$S@norm:0.8"
  mkdir -p $X/e12_s1
  CUDA_VISIBLE_DEVICES=0 $V --out $X/e12_s1 --ckpt_extra $X/c3_plain_s1/${M}_s1.pt --ckpt_extra2 $S --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_s1.log
  echo "== e12 seed 1 $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_s1.log | cut -c1-400
  one 0 anchor --anchor_rel 5 --keeps 1.0
) &
( one 1 vcg --vcam_groups 4 --cam_tri 1 --keeps 1.0
  one 1 gs05 --sampler gs --gs_frac 0.5 --keeps 1.0 --guard 0
  one 1 vcam10 --aug_vcam 1.0 --keeps 1.0
  one 1 gs --sampler gs --gs_frac 1.0 --keeps 1.0 --guard 0
  one 1 lpft --lp_epochs 2 --keeps 1.0
) &
wait
pack e13_k15.tgz
echo "ALL_DONE15 $(date +%H:%M:%S)"
