# Collapse trials on CUHK-SYSU (11,934 identities): the first two epochs of the usual 8-epoch schedule, guard off.
# Plain batch-hard triplet against its scale-normalised form, five seeds each. A run counts as collapsed when the
# mean pairwise distance of the features in epoch two is under 0.1.
. $WORK/kx.sh
mkdir -p $X/trials
trial() {  # gpu kind seed
  local g=$1 kind=$2 s=$3 n=trial_${2}_s$3
  CUDA_VISIBLE_DEVICES=$g $T --data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs --warmup_epochs 1 --epochs 8 --stop_after 2 --guard 0 --tri $kind --seed $s --keeps 1.0 --out $X/trials/$n 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "$n $(date +%H:%M:%S) :: $(grep -h STOPPED $L/$n.log | sed -E 's/.*STOPPED //')"
}
if [ "$(nvidia-smi -L | wc -l)" -ge 2 ]; then
  ( for s in ${SEEDS:-11 12 13 14 15}; do trial 0 bh $s; done ) &
  ( for s in ${SEEDS:-11 12 13 14 15}; do trial 1 sn $s; done ) &
  wait
else
  for s in ${SEEDS:-11 12 13 14 15}; do trial 0 sn $s; trial 0 bh $s; done
fi
pack e16_collapse.tgz
echo "ALL_DONE16 $(date +%H:%M:%S)"
