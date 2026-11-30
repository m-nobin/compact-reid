# E13 development runs. Target: CUHK03-NP detected. Sources: our Market-1501 specialist (seed 1) + public MSMT17.
. $WORK/kx.sh
TG="--mix_targets cuhk03-detected market"
one() {  # gpu tag [train flags]
  g=$1; tag=$2; shift 2
  spec $g ma 1 $tag "$@"
  c=$X/ma_${tag}_s1/${M}_s1.pt
  mix $g ma_${tag}_s1 --mix "own=$c" "ms+own=ms+$c" $TG
}
( one 0 dil --dilute_min 0.3
  one 0 all --dilute_min 0.3 --cam_tri 1 --cam_null 5
  spec 0 ma 1 plain
  c=$X/ma_plain_s1/${M}_s1.pt
  mix 0 ma_plain_s1 --mix "own=$c" "ms+own=ms+$c" "ms+own x1.25=ms+$c@1.25" "ms+own x1.5=ms+$c@1.5" $TG ) &
( one 1 camtri --cam_tri 1
  one 1 camnull --cam_null 5
  one 1 dil05 --dilute_min 0.5 ) &
wait
pack e13_k10.tgz
echo "ALL_DONE10 $(date +%H:%M:%S)"
