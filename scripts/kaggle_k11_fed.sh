# E14: a few rounds instead of one. Plain local training, equal-weight average, seed 1. One GPU ($G, default 0).
# Exploratory variants: RFLAGS adds training flags to rounds two and three (e.g. "--anchor_rel 5"), NSUF names the run.
. $WORK/kx.sh
G=${G:-0}; F=$X/fed; TG="--mix_targets cuhk03-detected market"
ep() { case $1 in ma) echo 3;; c3) echo 6;; cs) echo 2;; esac; }
for s in ${SITES:-ma c3 cs}; do [ -f $X/${s}_plain_s1/${M}_s1.pt ] || spec $G $s 1 plain; done
fed() {  # fed <name> <ms|-> <site> <site>   ms: the public MSMT17 weights join round one and return no update afterwards
  local n=$1$NSUF fz=$2 d r1 cur r p parts s head; shift 2; d=$F/$n; mkdir -p $d
  r1=""; for s in "$@"; do r1="$r1+$X/${s}_plain_s1/${M}_s1.pt"; done
  [ $fz = ms ] && r1="ms$r1" || r1="${r1#+}"
  mix $G fed_${n}_r1 --mix "r1=$r1" --mix_save $d $TG
  cur=$d/r1.pt
  for r in 2 3; do
    p=$((r-1)); parts=""
    for s in "$@"; do
      if [ $p = 1 ]; then head=$X/${s}_plain_s1/${M}_s1.pt; else head=$d/${s}_r$p/${M}_s1_r$p.pt; fi
      rspec $G $s $d/${s}_r$r r$r $cur $head $(ep $s) $RFLAGS
      parts="$parts+$d/${s}_r$r/${M}_s1_r$r.pt"
    done
    [ $fz = ms ] && parts="$cur$parts" || parts="${parts#+}"
    mix $G fed_${n}_r$r --mix "r$r=$parts" --mix_save $d $TG
    cur=$d/r$r.pt
  done
  pack e14_fed.tgz
}
for job in ${JOBS:-mk3 c33 mk2 c32}; do
  case $job in
    mk3) fed mk3 ms c3 cs;;   # Market   <- MSMT17 + CUHK03 + CUHK-SYSU
    c33) fed c33 ms ma cs;;   # CUHK03   <- Market + MSMT17 + CUHK-SYSU
    mk2) fed mk2 - c3 cs;;    # Market   <- CUHK03 + CUHK-SYSU
    c32) fed c32 - ma cs;;    # CUHK03   <- Market + CUHK-SYSU
  esac
done
echo "ALL_DONE11 $(date +%H:%M:%S)"
