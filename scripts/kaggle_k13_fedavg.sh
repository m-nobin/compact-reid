# E15: conventional FedAvg from CLIP, about the same total local training as E14 but spread over 12 rounds
# (1, 3 and 1 epochs per round for Market, CUHK03 and CUHK-SYSU), seed 1. Tested after rounds 1, 2, 3, 6, 9, 12.
. $WORK/kx.sh
F=$X/fedavg; TG="--mix_targets cuhk03-detected market"
epf() { case $1 in ma) echo 1;; c3) echo 3;; cs) echo 1;; esac; }
dat() { case $1 in ma) echo "--data $MARKET --cache $CACHE";; c3) echo "--data $CUHK/detected --cache /tmp/reid_cache_c3";; cs) echo "--data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs";; esac; }
fedavg() {  # fedavg <gpu> <name> <rounds> <site> <site>
  local g=$1 n=$2 R=$3 d cur r p parts s o init tg; shift 3; d=$F/$n; mkdir -p $d; cur=""
  for r in $(seq 1 $R); do
    p=$((r-1)); parts=""
    for s in "$@"; do
      o=$d/${s}_r$r; mkdir -p $o
      if [ $r = 1 ]; then init="--warmup_epochs 1"; else init="--warmup_epochs 0 --init_vit $cur --init_head $d/${s}_r$p/${M}_s1_r$p.pt"; fi
      CUDA_VISIBLE_DEVICES=$g $T $(dat $s) --seed 1 --epochs $(epf $s) $init --tag_suffix _r$r --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/fedavg_${n}_${s}_r$r.log
      parts="$parts+$o/${M}_s1_r$r.pt"
    done
    case " 1 2 3 6 9 12 " in *" $r "*) tg=$TG;; *) tg="--mix_targets none";; esac
    mix $g fedavg_${n}_r$r --mix "r$r=${parts#+}" --mix_save $d $tg
    cur=$d/r$r.pt
    if [ $p -ge 1 ]; then rm -f $d/*_r$p/${M}_s1_r$p.pt $d/r$p.pt; fi
    echo "fedavg $n round $r done $(date +%H:%M:%S)"
  done
}
[ -d /tmp/reid_cache_cs ] || { echo "CUHK-SYSU cache missing: run prep_cs() first"; exit 1; }
( fedavg 0 mk2 12 c3 cs ) &     # Market <- CUHK03 + CUHK-SYSU
( fedavg 1 c32 12 ma cs ) &     # CUHK03 <- Market + CUHK-SYSU
wait
pack e15_fedavg.tgz
echo "ALL_DONE13 $(date +%H:%M:%S)"
