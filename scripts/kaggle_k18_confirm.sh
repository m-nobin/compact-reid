# Fifth batch (30 Nov 2026). Everything that was fixed in the proposal before it is run comes first.
# A. Confirmation of the frozen local-training setting (virtual camera groups + photometric standardisation in training,
#    "vcgp") on the confirmation target: the CUHK03 site is trained with it, merged with the public MSMT17 model and tested
#    once on Market-1501. The same-seed plain merges are tested in the same session.
# B. Replication of rule C (site calibration) on seeds 2 and 3, each with its own draw of the 3,000 calibration images.
# C. Third seed of the development pair (plain and vcgp on the Market site, target CUHK03).
# 0. Features of the development target (CUHK03) for three merges, saved for offline work on site calibration.
# D. Reported, not used for any choice: the three-site pool with the vcgp CUHK03 specialist on Market; TIES and DARE as
#    server rules on the development target.
# E. With the time that is left before $STOP_AT: conventional FedAvg (E15), Market <- CUHK03 + CUHK-SYSU.
. $WORK/kx.sh
TD="--mix_targets cuhk03-detected"; TM="--mix_targets market"
VC="--vcam_groups 4 --cam_tri 1 --pnorm"
STOP=$(date -d "${STOP_AT:-17:45}" +%s)
fits() { [ $(( (STOP - $(date +%s)) / 60 )) -ge $1 ] || { echo "skipped (less than $1 min left): $2"; return 1; }; }
ck() { echo $X/$1_$2_s$3/${M}_s$3.pt; }                       # ck <site> <tag> <seed>
need() { local g=$1 site=$2 tag=$3 s=$4; shift 4; [ -f $(ck $site $tag $s) ] || spec $g $site $s $tag "$@" --keeps 1.0; }
waitfor() { until [ -f $1 ] && [ $(( $(date +%s) - $(stat -c %Y $1) )) -ge 20 ]; do sleep 20; done; }
healthy() { grep -h 'epoch' $L/$1.log | tail -n 1 | grep -q -E 'tri 0\.[01]'; }   # last epoch's triplet term under 0.2

rulec() {  # rulec <gpu> <seed>: CUHK03 and CUHK-SYSU specialists of that seed, then stage e12 on both targets
  local g=$1 s=$2 tag=plain
  need $g c3 plain $s
  need $g cs plain $s
  if ! healthy cs_plain_s$s; then
    echo "cuhk-sysu seed $s ended collapsed with the plain triplet ($(grep -c GUARD $L/cs_plain_s$s.log) rollbacks); training it again with the scale-normalised triplet"
    tag=sn
    need $g cs sn $s --tri sn
  fi
  mkdir -p $X/e12_s$s
  CUDA_VISIBLE_DEVICES=$g $V --out $X/e12_s$s --ckpt_extra $(ck c3 plain $s) --ckpt_extra2 $(ck cs $tag $s) --e12_cal_seed $s --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_s$s.log
  echo "== e12 seed $s (cuhk-sysu: $tag, calibration draw $s) $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_s$s.log | cut -c1-420
  python tools/select_mix2.py $X/e12_s$s/v2_results.json | cut -c1-330
  mix $g dump_dev_s$s $TD --mix_dump $WORK/feats --mix "m3s$s=ma+ms+$(ck cs $tag $s)" > /dev/null   # development features of this seed's pool
}
confirm() {  # confirm <gpu> <seed>: the frozen setting on the CUHK03 site, merged with MSMT17, on Market-1501
  local g=$1 s=$2
  need $g c3 vcgp $s $VC
  waitfor $(ck c3 plain $s)
  mix $g confirm_s$s $TM --mix "c3 plain=$(ck c3 plain $s)" "ms+c3 plain=ms+$(ck c3 plain $s)" "c3 vcgp=$(ck c3 vcgp $s)" "ms+c3 vcgp=ms+$(ck c3 vcgp $s)"
}
dev() {  # dev <gpu> <seed> <tag> [train flags]: Market site, merged with MSMT17, on the development target
  local g=$1 s=$2 tag=$3; shift 3
  need $g ma $tag $s "$@"
  mix $g ma_${tag}_s$s --mix "own=$(ck ma $tag $s)" "ms+own=ms+$(ck ma $tag $s)" $TD
}
fedavg() {  # fedavg <gpu> <name> <rounds> <site> <site>: from CLIP, 1 / 3 / 1 epochs per round for Market / CUHK03 / CUHK-SYSU
  local g=$1 n=$2 R=$3 d cur r p parts s o init tg e dt; shift 3; d=$X/fedavg/$n; mkdir -p $d; cur=""
  for r in $(seq 1 $R); do
    fits 14 "fedavg $n round $r" || break
    p=$((r-1)); parts=""
    for s in "$@"; do
      o=$d/${s}_r$r; mkdir -p $o
      case $s in ma) e=1; dt="--data $MARKET --cache $CACHE";; c3) e=3; dt="--data $CUHK/detected --cache /tmp/reid_cache_c3";; cs) e=1; dt="--data /tmp/reid_input/cuhksysu --cache /tmp/reid_cache_cs";; esac
      if [ $r = 1 ]; then init="--warmup_epochs 1"; else init="--warmup_epochs 0 --init_vit $cur --init_head $d/${s}_r$p/${M}_s1_r$p.pt"; fi
      CUDA_VISIBLE_DEVICES=$g $T $dt --seed 1 --epochs $e $init --tag_suffix _r$r --keeps 1.0 --out $o 2>&1 | grep --line-buffered -v Warn > $L/fedavg_${n}_${s}_r$r.log
      parts="$parts+$o/${M}_s1_r$r.pt"
    done
    case " 1 2 3 4 6 8 10 12 " in *" $r "*) tg="--mix_targets cuhk03-detected market";; *) tg="--mix_targets none";; esac
    mix $g fedavg_${n}_r$r --mix "r$r=${parts#+}" --mix_save $d $tg
    cur=$d/r$r.pt
    if [ $p -ge 1 ]; then rm -f $d/*_r$p/${M}_s1_r$p.pt $d/r$p.pt; fi
    echo "fedavg $n round $r done $(date +%H:%M:%S)"
    ( pack e13_k18a.tgz ) > /dev/null
  done
}

( rulec 0 2; pack e13_k18a.tgz
  fits 45 "development pair, seed 3" && { dev 0 3 plain; dev 0 3 vcgp $VC; pack e13_k18a.tgz; }
  fedavg 0 mk2 12 c3 cs
) &
( D3=""; [ -f $(ck cs sn 1) ] && D3="m3=ma+ms+$(ck cs sn 1)"   # features of the development target for offline calibration work
  mix 1 dump_dev $TD --mix_dump $WORK/feats --mix "ms=ms" "plain=ms+$(ck ma plain 1)" "vcgp=ms+$(ck ma vcgp 1)" $D3
  ( cd $WORK && tar cf feats_dev.tar feats && echo "packed feats_dev.tar $(du -h feats_dev.tar | cut -f1)" )
  confirm 1 1; confirm 1 2; pack e13_k18b.tgz
  rulec 1 3; pack e13_k18b.tgz
  fits 28 "confirmation, seed 3" && { confirm 1 3; pack e13_k18b.tgz; }
  S=$(ck cs sn 1)
  if [ -f $S ] && fits 32 "three-site pool with the vcgp CUHK03 specialist"; then
    mkdir -p $X/e12_vcgp_s1
    CUDA_VISIBLE_DEVICES=1 $V --out $X/e12_vcgp_s1 --ckpt_extra $(ck c3 vcgp 1) --ckpt_extra2 $S --e12_targets market --stages e12 2>&1 | grep --line-buffered -v Warn > $L/e12_vcgp_s1.log
    echo "== e12 on Market with the vcgp CUHK03 specialist (compare: e12_sn_s1) $(date +%H:%M:%S)"; grep -E "^\[e12\]|Error" $L/e12_vcgp_s1.log | cut -c1-420
    python tools/select_mix2.py $X/e12_sn_s1/v2_results.json $X/e12_vcgp_s1/v2_results.json | cut -c1-330
  fi
  P=$(ck ma plain 1)
  fits 14 "TIES and DARE" && mix 1 rules_ties_dare $TD --mix "ties 0.2=ms+$P@ties:0.2" "ties 0.5=ms+$P@ties:0.5" "ties 1.0=ms+$P@ties:1.0" "dare 0.5=ms+$P@dare:0.5" "dare 0.9=ms+$P@dare:0.9"
  if fits 9 "sealed Market features"; then   # for ONE run of a calibration method after it is frozen on the development target
    MM="ms+c3=ms+$(ck c3 plain 1)"; [ -f $S ] && MM="$MM m3=ms+$(ck c3 plain 1)+$S"
    mix 1 dump_market $TM --mix_dump $WORK/feats_market --mix $MM > /dev/null
    ( cd $WORK && tar cf feats_market_sealed.tar feats_market && echo "packed feats_market_sealed.tar $(du -h feats_market_sealed.tar | cut -f1)" )
  fi
  IFS=';' read -ra XS <<< "${DEVX:-}"
  for x in "${XS[@]}"; do   # extra development runs given at start time: DEVX="tag:flags;tag:flags"
    fits 24 "extra development run $x" && dev 1 1 ${x%%:*} ${x#*:}
  done
  pack e13_k18b.tgz
) &
wait
( cd $WORK && tar cf feats_dev2.tar feats && echo "packed feats_dev2.tar $(du -h feats_dev2.tar | cut -f1)" )
python tools/select_mix2.py $X/e12_s2/v2_results.json $X/e12_s3/v2_results.json 2>/dev/null | tail -n 1 | cut -c1-300
pack e13_k18.tgz
echo "ALL_DONE18 $(date +%H:%M:%S)"
