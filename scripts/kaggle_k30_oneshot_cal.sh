# Task 2b follow-up: the one-shot reference (E14: c3 plain s1 + cs plain s1, equal-weight merge) read out with the
# same frozen calibration as the FedAvg rounds, so both read-outs can be compared. Plain read-out should reproduce 61.9.
. $WORK/kx.sh
I=/kaggle/input/notebooks/mnobinur/notebookf87697b47c/e13
d=$X/oneshot_mk2; mkdir -p $d
CUDA_VISIBLE_DEVICES=0 $V --out $d --stages mix --mix "os=$I/c3_plain_s1/student_base_inherit12_s1.pt+$I/cs_plain_s1/student_base_inherit12_s1.pt" --mix_targets none --mix_save $d 2>&1 | grep -v Warn > $L/oneshot_mk2_mix.log
ls $d
mkdir -p $X/oneshot_mk2_eval
CUDA_VISIBLE_DEVICES=0 $V --out $X/oneshot_mk2_eval --stages dcc --dcc none --mix_targets market --mix "oneshot_mk2=$d/os.pt" 2>&1 | grep --line-buffered -v Warn > $L/oneshot_mk2_eval.log
echo "== oneshot mk2 $(date +%H:%M:%S)"; grep -E "^  [a-z]|Error" $L/oneshot_mk2_eval.log | sed -E 's/ +/ /g' | cut -c1-120
pack oneshot_mk2.tgz; echo "ALL_DONE30"
