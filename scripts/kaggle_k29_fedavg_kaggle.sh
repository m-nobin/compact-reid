# Task 2b on Kaggle (two T4s; Colab's free GPU limit ended the first attempt after round 2). Same plan and rule as k28;
# the two sites of a round train at the same time, one per GPU. Market-1501 target only (quota).
# Original header of k28:
# Task 2b on Colab (one T4): a fair FedAvg baseline with the same backbone and recipe. Plan fixed before any result.
#   Market-1501 unseen, sites CUHK03-NP + CUHK-SYSU (plain recipe, seed 1), from CLIP, 5 rounds.
#   Local epochs per round: CUHK03 5, CUHK-SYSU 2 (25 and 10 in total; the one-shot sites train 25 and 8).
#   Stabilised against the failure of E15: round 1 trains the heads first (--lp_epochs 1), every site keeps its own head
#   between rounds, the collapse guard is on (default). The global model is tested after every round, plain and with the
#   frozen calibration (camera statistics + cohort normalisation, 3,000 unlabelled images).
#   Reference: the one-shot merge of the same two plain site models, seed 1 (E14 round 1): 61.9 mAP on Market-1501.
#   Then, if the session lasts: CUHK03-NP unseen, sites Market-1501 (3 epochs per round, 15 in total; one-shot 12)
#   + CUHK-SYSU (2 per round). One-shot reference (E14): 35.6.
# Rule: one merge is called at least as good as FedAvg if FedAvg's last round is not more than 1.0 mAP above it (plain
#   read-out). Every round is reported; the best round is reported as well but not used for the rule (it is chosen on test).
. $WORK/kx.sh
F=$X/fedavg2; S=1; RR=5
ep() { case $1 in ma) echo 3;; c3) echo 5;; cs) echo 2;; esac; }
dat() { case $1 in ma) echo "--data $MARKET --cache $CACHE";; c3) echo "--data $CUHK/detected --cache /tmp/reid_cache_c3";; cs) echo "--data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs";; esac; }
fedavg() {  # fedavg <name> <target key> <site> <site>
  local n=$1 tg=$2 d r p parts s o init cur=""; shift 2; d=$F/$n; mkdir -p $d
  for r in $(seq 1 $RR); do
    p=$((r-1))
    [ $r -gt 1 ] && cur=$d/r$p.pt
    if [ -f $d/r$r.pt ] && [ -f $X/fedavg2_${n}_r${r}_eval/v2_results.json ]; then echo "skip $n round $r (done)"; continue; fi
    parts=""
    g=0
    for s in "$@"; do
      o=$d/${s}_r$r; mkdir -p $o
      if [ $r = 1 ]; then init="--warmup_epochs 1 --lp_epochs 1"; else init="--warmup_epochs 0 --init_vit $cur --init_head $d/${s}_r$p/${M}_s${S}_r$p.pt"; fi
      [ -f $o/${M}_s${S}_r$r.pt ] || ( CUDA_VISIBLE_DEVICES=$g $T $(dat $s) --seed $S --epochs $(ep $s) $init --tag_suffix _r$r --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/fedavg2_${n}_${s}_r$r.log ) &
      parts="$parts+$o/${M}_s${S}_r$r.pt"; g=$((1-g))
    done
    wait
    for s in "$@"; do echo "  site $s round $r $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/fedavg2_${n}_${s}_r$r.log | cut -c18-45)"; done
    CUDA_VISIBLE_DEVICES=0 $V --out $d --stages mix --mix "r$r=${parts#+}" --mix_targets none --mix_save $d 2>&1 | grep -v Warn > $L/fedavg2_${n}_mix_r$r.log
    mkdir -p $X/fedavg2_${n}_r${r}_eval
    CUDA_VISIBLE_DEVICES=0 $V --out $X/fedavg2_${n}_r${r}_eval --stages dcc --dcc none --mix_targets $tg --mix "fedavg_${n}_r$r=$d/r$r.pt" 2>&1 | grep --line-buffered -v Warn > $L/fedavg2_${n}_eval_r$r.log
    echo "== fedavg $n round $r $(date +%H:%M:%S)"; grep -E "^  [a-z]|Error" $L/fedavg2_${n}_eval_r$r.log | sed -E 's/ +/ /g' | cut -c1-120
    if [ $p -ge 2 ]; then rm -f $d/r$((p-1)).pt; fi       # keep the last two global models and every site model
    pack fedavg2_${n}.tgz
  done
}
[ -d /tmp/reid_cache_cs ] || { echo "CUHK-SYSU cache missing: run prep_cs() first"; exit 1; }
fedavg mk2 market c3 cs
pack fedavg2_all.tgz; echo "ALL_DONE28 $(date +%H:%M:%S)"
