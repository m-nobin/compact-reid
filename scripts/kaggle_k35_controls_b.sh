# k34 = k33 with a new order and two controls for the joining result. Written after seed 1 of (A) on Market-1501 was seen
# (base 62.7, join 70.4, alone 63.8); the two controls below were fixed before any of THEIR results.
# (D) SUPERVISED JOIN (control): the same protocol with the third site's labels in place of the clusters: three rounds of
#     4 epochs from the merged model with true identities, weights averaged back with equal weight. Shows how much of the
#     joining gain is lost by having no labels. Next to it the usual three-site merge (third site trained from CLIP with
#     labels) for the same seeds. Descriptive: label gap = sjoin - join.
# (E) PLAIN-CLUSTER JOIN (ablation, seed 1): the join with plain cosine clusters (--calib none). Descriptive.
# k33: three new pieces of evidence. Plans and rules written here before any of these results.
# (A) JOINING AN UNLABELLED SITE. Two labelled sites (public MSMT17 weights + CUHK-SYSU) are merged once. A third site has
#     images but no labels: it adapts the merged model with calibrated clusters (frozen E21 setting: calib full, eps 0.5,
#     3 rounds x 4 epochs) and its adapted model is averaged back with equal weight (join = mean of the three models).
#     Unseen target = the remaining dataset. Market-1501 unseen: unlabelled site CUHK03-NP. CUHK03-NP unseen: unlabelled
#     site Market-1501. Seeds 1-3. Read-outs on the unseen target: base (two labelled sites), join, half (merged + adapted,
#     descriptive), alone (the adapted model itself, descriptive). Reference from earlier runs: the same third site WITH
#     labels (three-site merge): Market 68.6, CUHK03 43.9.
#     RULE: joining is called helpful only if join >= base + 2.0 mAP (plain read-out, three-seed mean) on BOTH targets.
# (B) POOLED TRAINING, the bound that needs all images in one place: CUHK03-NP + CUHK-SYSU pooled (10 epochs) -> Market,
#     Market + CUHK-SYSU pooled (9 epochs) -> CUHK03-NP; same recipe as a plain site, scale-normalised triplet (the collapse
#     fix used for CUHK-SYSU), epochs chosen so the number of training samples equals the sum of the two site runs.
#     Next to it the one-shot merge of the two site models of the same seed. Descriptive, no rule.
# (C) FedAvg seeds 2 and 3 for Market (same recipe as k29) and seed 1 for CUHK03 (sites Market 3 ep + CUHK-SYSU 2 ep per
#     round, 5 rounds). RULE as before: one merge is at least as good if FedAvg's last round is not more than 1.0 above it.
# No target label is read except to score the test split (and the --diag line of the CUHK03 clustering).
# (F) POOLED, DOMAIN-BALANCED (control, seed 1). Written after pooled seed 1 on Market-1501 was seen (55.5, below the
#     one-shot merge 61.4): plain pooling draws identities uniformly, so the small site gets about 6% of the samples.
#     Here the small site's images are repeated (CUHK03-NP x8, Market-1501 x4) so both sites give about half of every
#     epoch; 6 epochs, about the same number of samples as before. Descriptive: reported next to the plain pooled row.
. $WORK/kx.sh
R=3; E=4
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"; ls $IN | tr '\n' ' '; echo
[ -d /tmp/reid_cache_cs ] || { echo "CUHK-SYSU cache missing: run prep_cs() first"; exit 1; }
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }
cs() { case $1 in 1) p cs sn 1;; 2) p cs plain 2;; 3) p cs sn 3;; esac; }
dccm() {
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc --dcc none "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
# join <gpu> <mk|c3 = unseen target> <seed>
join() {
  local g=$1 tgt=$2 S=$3 D TT HT o cur r dg=""
  case $tgt in
    mk) D="--data $CUHK/detected --cache /tmp/reid_cache_c3"; TT=market; HT=cuhk03-detected; dg="--diag";;
    c3) D="--data $MARKET --cache $CACHE"; TT=cuhk03-detected; HT=market;;
  esac
  o=$X/j_${tgt}_s$S
  if [ -f $X/j_${tgt}_s${S}_home/v2_results.json ]; then echo "skip join $tgt s$S (done)"; return; fi
  mkdir -p $o/start
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=ms+$(cs $S)" --mix_targets none --mix_save $o/start 2>&1 | grep -v Warn > $L/j_${tgt}_s${S}_start.log
  cur=$o/start/m.pt
  for r in $(seq 1 $R); do
    if [ ! -s $o/r$r/${M}_s$S.pt ]; then
      CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz $dg --calib full --eps 0.5 2>&1 | grep --line-buffered -v Warn > $L/j_${tgt}_s${S}_c$r.log
      grep -hE "^\[adapt\]|Error" $L/j_${tgt}_s${S}_c$r.log | sed -E "s/^\[adapt\]/[adapt j_${tgt}_s$S r$r]/" | cut -c1-330
      CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/j_${tgt}_s${S}_t$r.log
      echo "round $r of j_${tgt}_s$S $(date +%H:%M:%S) ::$(grep -h 'keep 1.00' $L/j_${tgt}_s${S}_t$r.log | cut -c18-45)"
    fi
    cur=$o/r$r/${M}_s$S.pt
  done
  dccm $g j_${tgt}_s${S}_eval --mix_targets $TT --mix "base=ms+$(cs $S)" "join=ms+$(cs $S)+$cur" "half=$o/start/m.pt+$cur" "alone=$cur"
  dccm $g j_${tgt}_s${S}_home --mix_targets $HT --mix "site=$cur" "join=ms+$(cs $S)+$cur" "base=ms+$(cs $S)"
  : > $o/start/m.pt; : > $o/r1/${M}_s$S.pt; : > $o/r2/${M}_s$S.pt     # keep the final adapted model only (the others become empty files)
  pack t33_q$g.tgz
}
mkpool() {  # mkpool <pooled cache dir> <cache A (gives query/gallery for the home check)> <cache B>
  python - "$1" "$2" "$3" "${4:-1}" <<'PY'
import sys, os, json, numpy as np
out, a, b = sys.argv[1:4]
rep = int(sys.argv[4]) if len(sys.argv) > 4 else 1      # dataset A is written rep times (same identities): domain-balanced sampling
os.makedirs(out, exist_ok=True)
A, B = (np.load(os.path.join(d, "market_train.npy"), mmap_mode="r") for d in (a, b))
ma, mb = (json.load(open(os.path.join(d, "market_train.json"))) for d in (a, b))
nA = len(A) * rep
arr = np.lib.format.open_memmap(os.path.join(out, "market_train.partial.npy"), mode="w+", dtype=np.uint8, shape=(nA + len(B),) + A.shape[1:])
for i in range(rep):
    arr[i * len(A):(i + 1) * len(A)] = A
arr[nA:] = B; arr.flush(); del arr
na, ca = max(ma["pids"]) + 1, max(ma["camids"]) + 1
json.dump({"paths": ma["paths"] * rep + mb["paths"], "pids": ma["pids"] * rep + [p + na for p in mb["pids"]],
           "camids": ma["camids"] * rep + [c + ca for c in mb["camids"]]}, open(os.path.join(out, "market_train.json"), "w"))
os.rename(os.path.join(out, "market_train.partial.npy"), os.path.join(out, "market_train.npy"))
for s in ("query", "gallery"):
    for e in ("npy", "json"):
        dst = os.path.join(out, f"market_{s}.{e}")
        if not os.path.exists(dst):
            os.symlink(os.path.join(a, f"market_{s}.{e}"), dst)
print("POOL_OK", out, nA + len(B), "images", na + max(mb["pids"]) + 1, "identities", "rep", rep)
PY
}
# pooled <gpu> <mk|c3 = unseen target> <seed>
pooled() {
  local g=$1 tgt=$2 S=$3 pc a dd ep tg site o specs v f
  case $tgt in
    mk) pc=/tmp/reid_cache_pool_c3cs; a=/tmp/reid_cache_c3; dd=$CUHK/detected; ep=10; tg=market; site=c3;;
    c3) pc=/tmp/reid_cache_pool_macs; a=$CACHE; dd=$MARKET; ep=9; tg=cuhk03-detected; site=ma;;
  esac
  o=$X/pool_${tgt}_s$S
  if [ -f $X/pool_${tgt}_s${S}_eval/v2_results.json ]; then echo "skip pooled $tgt s$S (done)"; return; fi
  [ -f $pc/market_train.npy ] || { mkpool $pc $a /tmp/reid_cache_cs; df -h /tmp | tail -n 1; }
  mkdir -p $o
  [ -f $o/${M}_s$S.pt ] || CUDA_VISIBLE_DEVICES=$g $T --data $dd --cache $pc --warmup_epochs 1 --epochs $ep --seed $S --tri sn --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/pool_${tgt}_s$S.log
  echo "end pooled $tgt s$S $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/pool_${tgt}_s$S.log | cut -c18-45) :: $(grep -h 'epoch' $L/pool_${tgt}_s$S.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-90)"
  specs=("pooled=$o/${M}_s$S.pt")
  for v in plain vcgp; do f=$(p $site $v $S); [ -f $f ] && specs+=("os2_$v=$f+$(cs $S)"); done
  dccm $g pool_${tgt}_s${S}_eval --mix_targets $tg --mix "${specs[@]}"
  pack t33_q$g.tgz
}
# vjoin <gpu> <mk|c3 = unseen target> <seed> <sup|plainc>   (controls D and E)
vjoin() {
  local g=$1 tgt=$2 S=$3 kind=$4 D TT HT site o cur r specs v f
  case $tgt in
    mk) D="--data $CUHK/detected --cache /tmp/reid_cache_c3"; TT=market; HT=cuhk03-detected; site=c3;;
    c3) D="--data $MARKET --cache $CACHE"; TT=cuhk03-detected; HT=market; site=ma;;
  esac
  o=$X/${kind}_${tgt}_s$S
  if [ -f $X/${kind}_${tgt}_s${S}_home/v2_results.json ]; then echo "skip $kind $tgt s$S (done)"; return; fi
  mkdir -p $o/start
  CUDA_VISIBLE_DEVICES=$g $V --out $o/start --stages mix --mix "m=ms+$(cs $S)" --mix_targets none --mix_save $o/start 2>&1 | grep -v Warn > $L/${kind}_${tgt}_s${S}_start.log
  cur=$o/start/m.pt
  for r in $(seq 1 $R); do
    if [ ! -s $o/r$r/${M}_s$S.pt ]; then
      if [ $kind = sup ]; then
        CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/${kind}_${tgt}_s${S}_t$r.log
      else
        CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $D --name market --out $o/labels_r$r.npz --calib none --eps 0.5 2>&1 | grep --line-buffered -v Warn > $L/${kind}_${tgt}_s${S}_c$r.log
        CUDA_VISIBLE_DEVICES=$g $T $D --warmup_epochs 1 --epochs $E --seed $S --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/${kind}_${tgt}_s${S}_t$r.log
      fi
      echo "round $r of ${kind}_${tgt}_s$S $(date +%H:%M:%S) ::$(grep -h 'keep 1.00' $L/${kind}_${tgt}_s${S}_t$r.log | cut -c18-45)"
    fi
    cur=$o/r$r/${M}_s$S.pt
  done
  specs=("${kind}join=ms+$(cs $S)+$cur" "${kind}half=$o/start/m.pt+$cur" "${kind}alone=$cur")
  if [ $kind = sup ]; then for v in plain vcgp; do f=$(p $site $v $S); [ -f $f ] && specs+=("lab3_$v=ms+$f+$(cs $S)"); done; fi
  dccm $g ${kind}_${tgt}_s${S}_eval --mix_targets $TT --mix "${specs[@]}"
  dccm $g ${kind}_${tgt}_s${S}_home --mix_targets $HT --mix "site=$cur" "${kind}join=ms+$(cs $S)+$cur"
  : > $o/start/m.pt; : > $o/r1/${M}_s$S.pt; : > $o/r2/${M}_s$S.pt
  pack t33_q$g.tgz
}
# pooledb <gpu> <mk|c3 = unseen target> <seed>   (control F: pooled training with domain-balanced sampling)
pooledb() {
  local g=$1 tgt=$2 S=$3 pc a dd rep tg o
  case $tgt in
    mk) pc=/tmp/reid_cache_poolb_c3cs; a=/tmp/reid_cache_c3; dd=$CUHK/detected; rep=8; tg=market;;
    c3) pc=/tmp/reid_cache_poolb_macs; a=$CACHE; dd=$MARKET; rep=4; tg=cuhk03-detected;;
  esac
  o=$X/poolb_${tgt}_s$S
  if [ -f $X/poolb_${tgt}_s${S}_eval/v2_results.json ]; then echo "skip pooledb $tgt s$S (done)"; return; fi
  [ -f $pc/market_train.npy ] || { mkpool $pc $a /tmp/reid_cache_cs $rep; df -h /tmp | tail -n 1; }
  mkdir -p $o
  [ -s $o/${M}_s$S.pt ] || CUDA_VISIBLE_DEVICES=$g $T --data $dd --cache $pc --warmup_epochs 1 --epochs 6 --seed $S --tri sn --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/poolb_${tgt}_s$S.log
  echo "end pooledb $tgt s$S $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/poolb_${tgt}_s$S.log | cut -c18-45) :: $(grep -h 'epoch' $L/poolb_${tgt}_s$S.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-90)"
  dccm $g poolb_${tgt}_s${S}_eval --mix_targets $tg --mix "pooledb=$o/${M}_s$S.pt"
  pack t33_q$g.tgz
}
F=$X/fedavg3; RR=5
ep() { case $1 in ma) echo 3;; c3) echo 5;; cs) echo 2;; esac; }
dat() { case $1 in ma) echo "--data $MARKET --cache $CACHE";; c3) echo "--data $CUHK/detected --cache /tmp/reid_cache_c3";; cs) echo "--data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs";; esac; }
# fedavg1 <gpu> <name> <target key> <seed> <site> <site>     (one GPU, the sites of a round one after the other)
fedavg1() {
  local g=$1 n=$2 tg=$3 S=$4 d r q parts s o init cur=""; shift 4; d=$F/$n; mkdir -p $d
  for r in $(seq 1 $RR); do
    q=$((r-1))
    [ $r -gt 1 ] && cur=$d/r$q.pt
    if [ -f $X/fedavg3_${n}_r${r}_eval/v2_results.json ] && { [ -f $d/r$r.pt ] || [ $r -lt $RR ]; }; then echo "skip $n round $r (done)"; continue; fi
    parts=""
    for s in "$@"; do
      o=$d/${s}_r$r; mkdir -p $o
      if [ $r = 1 ]; then init="--warmup_epochs 1 --lp_epochs 1"; else init="--warmup_epochs 0 --init_vit $cur --init_head $d/${s}_r$q/${M}_s${S}_r$q.pt"; fi
      [ -f $o/${M}_s${S}_r$r.pt ] || CUDA_VISIBLE_DEVICES=$g $T $(dat $s) --seed $S --epochs $(ep $s) $init --tag_suffix _r$r --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/fedavg3_${n}_${s}_r$r.log
      parts="$parts+$o/${M}_s${S}_r$r.pt"
      echo "  site $s round $r $(date +%H:%M:%S) :: home$(grep -h 'keep 1.00' $L/fedavg3_${n}_${s}_r$r.log | cut -c18-45)"
    done
    CUDA_VISIBLE_DEVICES=$g $V --out $d --stages mix --mix "r$r=${parts#+}" --mix_targets none --mix_save $d 2>&1 | grep -v Warn > $L/fedavg3_${n}_mix_r$r.log
    mkdir -p $X/fedavg3_${n}_r${r}_eval
    CUDA_VISIBLE_DEVICES=$g $V --out $X/fedavg3_${n}_r${r}_eval --stages dcc --dcc none --mix_targets $tg --mix "fedavg_${n}_r$r=$d/r$r.pt" 2>&1 | grep --line-buffered -v Warn > $L/fedavg3_${n}_eval_r$r.log
    echo "== fedavg $n round $r $(date +%H:%M:%S)"; grep -E "^  [a-z]|Error" $L/fedavg3_${n}_eval_r$r.log | sed -E 's/ +/ /g' | cut -c1-120
    if [ $q -ge 1 ]; then   # keep the last round only: older models are overwritten with empty files
      : > $d/r$q.pt; for s in "$@"; do : > $d/${s}_r$q/${M}_s${S}_r$q.pt; done
    fi
    pack t33_q$g.tgz
  done
}
df -h /tmp /kaggle/working | tail -n 2
( for s in 1 2 3; do join 0 mk $s; join 0 c3 $s; done
  for s in 1 2 3; do vjoin 0 mk $s sup; vjoin 0 c3 $s sup; done
  vjoin 0 mk 1 plainc; vjoin 0 c3 1 plainc
  fedavg1 0 mk2s2 market 2 c3 cs
  fedavg1 0 c32s1 cuhk03-detected 1 ma cs
  fedavg1 0 mk2s3 market 3 c3 cs ) &
( pooled 1 mk 1; pooled 1 c3 1
  pooledb 1 mk 1; pooledb 1 c3 1
  for s in 2 3; do pooled 1 mk $s; pooled 1 c3 $s; done ) &
wait
pack t33_all.tgz; echo "ALL_DONE35 $(date +%H:%M:%S)"
