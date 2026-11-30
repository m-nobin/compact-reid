# Shared helpers for the E13 runs. Source this file: . $WORK/kx.sh
cd $CODE
export PYTHONUNBUFFERED=1
L=$WORK/logs; X=$WORK/e13; INIT=$(dirname $CK_MA)/clip_init.pth; M=student_base_inherit12
mkdir -p $L $X
V="python -m reid_pilot.v2 --market $MARKET --cuhk $CUHK --ckpt_market $CK_MA --ckpt_msmt $CK_MS --cache $CACHE"
T="python -m reid_pilot.train --ckpt $INIT --arch inherit12 --variant base --lr 0.001 --backbone_lr_mult 0.02"

# spec <gpu> <site: ma|c3|cs> <seed> <tag> [extra train flags]   -> $X/<site>_<tag>_s<seed>/
spec() {
  local g=$1 site=$2 s=$3 tag=$4 o n d; shift 4
  o=$X/${site}_${tag}_s$s; n=${site}_${tag}_s$s; mkdir -p $o
  case $site in
    ma) d="--data $MARKET --warmup_epochs 1 --epochs 12 --cache $CACHE";;
    c3) d="--data $CUHK/detected --warmup_epochs 2 --epochs 25 --cache /tmp/reid_cache_c3";;
    cs) d="--data /tmp/reid_input/cuhksysu --warmup_epochs 1 --epochs 8 --cache /tmp/reid_cache_cs";;
  esac
  echo "start $n $(date +%H:%M:%S)"
  CUDA_VISIBLE_DEVICES=$g $T $d --seed $s --out $o "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "end $n $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/$n.log | cut -c18-45) :: $(grep -h 'epoch' $L/$n.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-110)"
}

# rspec <gpu> <site> <outdir> <tag> <merged model> <previous checkpoint of this site (head)> <epochs>   (a later round)
rspec() {
  local g=$1 site=$2 o=$3 tag=$4 iv=$5 ih=$6 e=$7 d n; mkdir -p $o
  case $site in
    ma) d="--data $MARKET --cache $CACHE";;
    c3) d="--data $CUHK/detected --cache /tmp/reid_cache_c3";;
    cs) d="--data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs";;
  esac
  n=$(basename $(dirname $o))_$(basename $o)
  shift 7
  CUDA_VISIBLE_DEVICES=$g $T $d --seed 1 --warmup_epochs 1 --epochs $e --init_vit $iv --init_head $ih --tag_suffix _$tag --out $o "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "end $n $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/$n.log | cut -c18-45) :: $(grep -h 'epoch' $L/$n.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-80)"
}

# mix <gpu> <name> [v2 flags, e.g. --mix "label=ms+/path.pt" --mix_targets ...]   -> $X/<name>/v2_results.json
mix() {
  local g=$1 n=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages mix "$@" 2>&1 | grep --line-buffered -v Warn > $L/mix_$n.log
  echo "== mix $n $(date +%H:%M:%S)"
  grep -E "^\[mix\]|mAP|Error" $L/mix_$n.log | sed -E 's/ +/ /g; s/\(chance [0-9]+\) //' | cut -c1-150
}

pack() {  # results without model weights
  ( cd $WORK && tar czf $1 --exclude='*.pt' --exclude='*.pth' --exclude='*.partial' --exclude='__pycache__' e13 logs *.sh reid-pilot/reid_pilot 2>/dev/null
    echo "packed $1 $(du -h $1 | cut -f1)" )   # in a subshell: the caller stays in the code folder
}
