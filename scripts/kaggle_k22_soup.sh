# Ninth batch (1 Dec). Development target CUHK03.
# E19, site soups (evaluation only): a site sends the average of three of its own models (three seeds) in place of one
#      model; the server averages the sites as before (one vote per site).
# E21, label-free site adaptation: the merged model clusters the site's unlabelled train-split images with CALIBRATED
#      distances (camera statistics + cross-camera cohort normalisation), then trains on the clusters as if they were
#      identities; three rounds. Control: the same with plain distances. No identity label of the site is used; the
#      DIAGNOSTIC part of the [adapt] lines reads them only to print cluster quality (development target only).
. $WORK/kx.sh
A=$(find /kaggle/input -path "*ma_vcgp_s1*" -name "${M}_s1.pt" | head -n 1)
[ -n "$A" ] || { echo "saved specialists not found under /kaggle/input"; exit 1; }
IN=$(dirname $(dirname $A)); echo "specialists from $IN"
p() { echo $IN/$1_$2_s$3/${M}_s$3.pt; }                                   # p <site> <tag> <seed>
TD="--mix_targets cuhk03-detected --dcc none"
C3="--data $CUHK/detected --cache /tmp/reid_cache_c3"
MG=$X/merged; mkdir -p $MG
dcc() {  # dcc <gpu> <name> [v2 flags]
  local g=$1 n=$2; shift 2
  mkdir -p $X/$n
  CUDA_VISIBLE_DEVICES=$g $V --out $X/$n --stages dcc "$@" 2>&1 | grep --line-buffered -v Warn > $L/$n.log
  echo "== dcc $n $(date +%H:%M:%S)"
  grep -E "^\[dcc\]|^  [a-z]|Error" $L/$n.log | sed -E 's/: [0-9]+ calibration.*//; s/ +/ /g' | cut -c1-110
}
adapt() {  # adapt <gpu> <tag> <rounds> <epochs per round> [flags of reid_pilot.adapt]
  local g=$1 tag=$2 R=$3 E=$4 cur=$MG/full3.pt o=$X/ad_$2 r mixes=(); shift 4
  mkdir -p $o
  for r in $(seq 1 $R); do
    CUDA_VISIBLE_DEVICES=$g python -m reid_pilot.adapt --model $cur $C3 --name market --out $o/labels_r$r.npz --diag "$@" 2>&1 | grep --line-buffered -v Warn > $L/ad_${tag}_c$r.log
    grep -hE "^\[adapt\]|Error" $L/ad_${tag}_c$r.log | sed -E "s/^\[adapt\]/[adapt $tag r$r]/" | cut -c1-340
    CUDA_VISIBLE_DEVICES=$g $T $C3 --warmup_epochs 1 --epochs $E --seed 1 --keeps 1.0 --init_vit $cur --pseudo $o/labels_r$r.npz --out $o/r$r 2>&1 | grep --line-buffered -v Warn > $L/ad_${tag}_t$r.log
    cur=$o/r$r/${M}_s1.pt
    mixes+=("${tag}_r$r=$cur")
    echo "round $r of $tag $(date +%H:%M:%S) :: test, plain cosine$(grep -h 'keep 1.00' $L/ad_${tag}_t$r.log | cut -c18-45) :: $(grep -h 'epoch' $L/ad_${tag}_t$r.log | tail -n 1 | sed -E 's/.*sec [0-9.]+ //' | cut -c1-90)"
  done
  dcc $g ad_${tag}_eval $TD --mix "${mixes[@]}"
}
MA="($(p ma vcgp 1)|$(p ma vcgp 2)|$(p ma vcgp 3))"
CS="($(p cs sn 1)|$(p cs plain 2)|$(p cs sn 3))"
F3="ms+$(p ma vcgp 1)+$(p cs sn 1)"
( CUDA_VISIBLE_DEVICES=0 $V --out $X/mk_merged --stages mix --mix "full3=$F3" --mix_targets cuhk03-detected --mix_save $MG 2>&1 | grep -v Warn > $L/mk_merged.log
  ls $MG | tr '\n' ' '; echo
  dcc 0 soup_a $TD --mix "soup3=ms+$MA+$CS" "soup_ma_only=ms+$MA+$(p cs sn 1)" "soup_cs_only=ms+$(p ma vcgp 1)+$CS" "soup2=ms+$MA" ) &
( dcc 1 soup_b $TD --mix "flat7=ms+$(p ma vcgp 1)+$(p ma vcgp 2)+$(p ma vcgp 3)+$(p cs sn 1)+$(p cs plain 2)+$(p cs sn 3)" "two_s1=ms+$(p ma vcgp 1)" "ma_soup_alone=$MA" ) &
wait
( adapt 0 cal 3 4 --calib full --eps 0.5 ) &
( adapt 1 raw 3 4 --calib none --eps 0.5 ) &
wait
pack e13_k22.tgz; echo "ALL_DONE22 $(date +%H:%M:%S)"
