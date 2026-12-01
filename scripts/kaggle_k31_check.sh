# Sanity check for k30 (one-shot read-out gave 2.1 mAP): read out each input site model alone on Market.
. $WORK/kx.sh
I=/kaggle/input/notebooks/mnobinur/notebookf87697b47c/e13
ls -la $I/c3_plain_s1 $I/cs_plain_s1 $X/fedavg2/mk2/c3_r1 | head -20
python -c "import torch;d=torch.load('$I/c3_plain_s1/student_base_inherit12_s1.pt',map_location='cpu',weights_only=False);e=torch.load('$X/fedavg2/mk2/c3_r1/student_base_inherit12_s1_r1.pt',map_location='cpu',weights_only=False);f=lambda x: list(x.keys())[:6] if isinstance(x,dict) else type(x);print('IN',f(d),len(d));print('FA',f(e),len(e))"
for m in c3_plain_s1 cs_plain_s1; do
  mkdir -p $X/chk_$m
  CUDA_VISIBLE_DEVICES=0 $V --out $X/chk_$m --stages dcc --dcc none --mix_targets market --mix "$m=$I/$m/student_base_inherit12_s1.pt" 2>&1 | grep -v Warn > $L/chk_$m.log
  echo "== $m"; grep -E "^  [a-z]|Error" $L/chk_$m.log | sed -E 's/ +/ /g' | cut -c1-120
done
echo ALL_DONE31
