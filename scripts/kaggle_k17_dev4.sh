# Fourth batch.
# GPU 0: collapse trials on CUHK-SYSU (plain against scale-normalised triplet, guard off), then a full CUHK-SYSU run with the
#        scale-normalised triplet, the three-site rules and site calibration with it.
# GPU 1: development runs on the Market-1501 site (target CUHK03-NP detected), stacking what helped so far, then seed 2.
. $WORK/kx.sh
TD="--mix_targets cuhk03-detected"
P=$X/ma_plain_s1/${M}_s1.pt
mkdir -p $X/trials
one() {  # gpu seed tag -- train flags
  local g=$1 s=$2 tag=$3 c; shift 3
  spec $g ma $s $tag "$@"
  c=$X/ma_${tag}_s$s/${M}_s$s.pt
  mix $g ma_${tag}_s$s --mix "own=$c" "ms+own=ms+$c" $TD
}
trial() {  # gpu kind seed
  local g=$1 kind=$2 s=$3 n=trial_${2}_s$3
  CUDA_VISIBLE_DEVICES=$g $T --data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs --warmup_epochs 1 --epochs 8 --stop_after 2 --guard 0 --tri $kind --seed $s --keeps 1.0 --out $X/trials/$n 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "$n $(date +%H:%M:%S) :: $(grep -h STOPPED $L/$n.log | sed -E 's/.*STOPPED //')"
}
( for s in ${SEEDS:-11 12 13}; do trial 0 sn $s; trial 0 bh $s; done
  spec 0 cs 1 sn --tri sn --keeps 1.0
  grep -h GUARD $L/cs_sn_s1.log | cut -c1-150
  S=$X/cs_sn_s1/${M}_s1.pt
  mix 0 lab3_sn_dev $TD --mix "m3 x1.0=ms+$P+$S" "m3 x0.8=ms+$P+$S@0.8" "m3 x1.22=ms+$P+$S@1.22" "m3 x1.5=ms+$P+$S@1.5" "m3 norm0.7=ms+$P+$S@norm:0.7" "m3 norm0.8=ms+$P+$S@norm:0.8"
  mkdir -p $X/e12_sn_s1
  CUDA_VISIBLE_DEVICES=0 $V --out $X/e12_sn_s1 --ckpt_extra $X/c3_plain_s1/${M}_s1.pt --ckpt_extra2 $S --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_sn_s1.log
  echo "== e12 (CUHK-SYSU with the scale-normalised triplet) $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_sn_s1.log | cut -c1-420
) &
( LPF=$X/ma_lpft_s1/${M}_s1.pt   # head-first specialist: much better alone (37.0), little better merged (45.2): is it under-weighted?
  mix 1 lpft_rules $TD --mix "lp x1.25=ms+$LPF@1.25" "lp norm0.8=ms+$LPF@norm:0.8" "lp norm1.0=ms+$LPF@norm:1.0" "lp bal=ms+$LPF@bal:1" "plain bal=ms+$P@bal:1"
  one 1 1 vcglp --vcam_groups 4 --cam_tri 1 --lp_epochs 2 --keeps 1.0
  one 1 1 vcgp --vcam_groups 4 --cam_tri 1 --pnorm --keeps 1.0
  one 1 1 sn --tri sn --keeps 1.0
  one 1 1 vcg8 --vcam_groups 8 --cam_tri 1 --keeps 1.0
  one 1 1 vcgsn --vcam_groups 4 --cam_tri 1 --tri sn --keeps 1.0
  one 1 2 vcg --vcam_groups 4 --cam_tri 1 --keeps 1.0
  one 1 2 vcgp --vcam_groups 4 --cam_tri 1 --pnorm --keeps 1.0
) &
wait
pack e13_k17.tgz
echo "ALL_DONE17 $(date +%H:%M:%S)"
