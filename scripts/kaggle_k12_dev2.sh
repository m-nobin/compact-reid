# Second development batch. Target: CUHK03-NP detected only. Market-1501 site (seed 1) + public MSMT17 (+ CUHK-SYSU).
. $WORK/kx.sh
TD="--mix_targets cuhk03-detected"
P=$X/ma_plain_s1/${M}_s1.pt
one() {  # gpu tag mixflags -- train flags
  local g=$1 tag=$2 mf=$3 c; shift 3
  spec $g ma 1 $tag "$@"
  c=$X/ma_${tag}_s1/${M}_s1.pt
  mix $g ma_${tag}_s1 --mix "own=$c" "ms+own=ms+$c" $TD $mf
}
( # GPU 0: CUHK-SYSU specialist, then the three-site rule sweep, then site calibration
  [ -f $X/cs_plain_s1/${M}_s1.pt ] || spec 0 cs 1 plain
  S=$X/cs_plain_s1/${M}_s1.pt
  mix 0 lab3_dev $TD --mix "m3 x1.0=ms+$P+$S" "m3 x0.8=ms+$P+$S@0.8" "m3 x1.22=ms+$P+$S@1.22" "m3 x1.5=ms+$P+$S@1.5" \
      "m3 norm0.6=ms+$P+$S@norm:0.6" "m3 norm0.7=ms+$P+$S@norm:0.7" "m3 norm0.8=ms+$P+$S@norm:0.8" \
      "m3 stock=ms+$P+$S@stock:1" "m3 stock0.5=ms+$P+$S@stock:0.5"
  # site calibration with the new cross-camera scores (seed 1): every mix of the specialists that never saw the target
  while [ ! -f $X/c3_plain_s1/${M}_s1.pt ]; do sleep 20; done
  mkdir -p $X/e12_s1
  CUDA_VISIBLE_DEVICES=0 $V --out $X/e12_s1 --ckpt_extra $X/c3_plain_s1/${M}_s1.pt --ckpt_extra2 $S --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_s1.log
  echo "== e12 seed 1 $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_s1.log | cut -c1-330
) &
( # GPU 1: CUHK03 specialist, two-site rule sweep, camera task vector, simulated-camera augmentation, input standardisation
  [ -f $X/c3_plain_s1/${M}_s1.pt ] || spec 1 c3 1 plain
  mix 1 lab2_dev $TD --mix "m2 x0.8=ms+$P@0.8" "m2 x0.9=ms+$P@0.9" "m2 x1.1=ms+$P@1.1" \
      "m2 norm0.6=ms+$P@norm:0.6" "m2 norm0.7=ms+$P@norm:0.7" "m2 norm0.8=ms+$P@norm:0.8" \
      "m2 stock=ms+$P@stock:1" "m2 stock0.5=ms+$P@stock:0.5"
  mkdir -p $X/ma_cam_s1
  CUDA_VISIBLE_DEVICES=1 $T --data $MARKET --cache $CACHE --label cam --p 6 --k 10 --warmup_epochs 1 --epochs 3 --seed 1 --tag_suffix _cam --out $X/ma_cam_s1 2>&1 | grep --line-buffered -v Warn > $L/ma_cam_s1.log
  echo "end ma_cam_s1 $(date +%H:%M:%S) :: $(grep -h 'epoch' $L/ma_cam_s1.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-80)"
  mix 1 camneg_dev $TD --mix "m2=ms+$P" --mix_neg $X/ma_cam_s1/${M}_s1_cam.pt --mix_neg_lams 0.1 0.25 0.5 --mix_pnorm also
  one 1 vcam "" --aug_vcam 0.5
  one 1 pnorm "--mix_pnorm also" --pnorm
) &
wait
pack e13_k12.tgz
echo "ALL_DONE12 $(date +%H:%M:%S)"
