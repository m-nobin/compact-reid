# Run scripts

Each batch of experiments was one shell script, started inside a Kaggle or Colab session after the setup notebook had
run. The setup notebook writes them into the working folder under the short name in the second column. Each script
describes its plan in its first lines. The confirmation runs and the later scripts also state the pass rule there,
written before those results existed.

All scripts expect the variables the setup notebook sets (`CODE`, `WORK`, `MARKET`, `CUHK`, `CK_MA`, `CK_MS`, `CACHE`).

"Reads saved site models" means the script looks for site models from an earlier session under `/kaggle/input`. Those
models are not in this repository. Run the scripts marked "no" first to train them, or start with `k11.sh`.

| Script | Name in the session | What it runs | Reads saved site models |
| --- | --- | --- | --- |
| `kaggle_kx_common.sh` | `kx.sh` | Shared helpers (`spec`, `rspec`, `mix`, `pack`). The other scripts source it. | no |
| `kaggle_k10_dev.sh` | `k10.sh` | Merge-aware local training, development runs on CUHK03-NP. | no |
| `kaggle_k11_fed.sh` | `k11.sh` | One, two and three rounds. Trains its site models from CLIP. One GPU. | no |
| `kaggle_k12_dev2.sh` | `k12.sh` | Second development batch: server rules, camera task vector, augmentation, calibration scores. | no |
| `kaggle_k13_fedavg.sh` | `k13.sh` | FedAvg from CLIP over 12 rounds at about the same total local training. | no |
| `kaggle_k15_dev3.sh` | `k15.sh` | Third development batch: guarded CUHK-SYSU run, virtual camera groups, graph sampling, anchor, head first. | no |
| `kaggle_k16_collapse.sh` | `k16.sh` | Collapse trials on CUHK-SYSU, plain against scale-normalised triplet. | no |
| `kaggle_k17_dev4.sh` | `k17.sh` | Fourth development batch. | no |
| `kaggle_k18_confirm.sh` | `k18.sh` | The frozen local training tested once on Market-1501, rule C on seeds 2 and 3, TIES and DARE. | no |
| `kaggle_k19_full.sh` | `k19.sh` | Features of the two-site and three-site merges for the calibration, two ablations of the frozen setting. | yes |
| `kaggle_k20_dcc.sh` | `k20.sh` | Camera calibration inside the network. Evaluation only. | yes |
| `kaggle_k21_e17.sh` | `k21.sh` | Camera calibration during site training, and score ensembles as a reference. | yes |
| `kaggle_k22_soup.sh` | `k22.sh` | Site soups, and the first label-free site adaptation on CUHK03-NP. | yes |
| `kaggle_k23_adapt_market.sh` | `k23.sh` | Adaptation on Market-1501, one run with the setting frozen on CUHK03-NP. | yes |
| `kaggle_k24_adapt_seeds.sh` | `k24.sh` | Adaptation with the frozen setting: more seeds and one ablation. | yes |
| `kaggle_k25_adapt_v2.sh` | `k25.sh` | Three changes to the adaptation, CUHK03-NP only. | yes |
| `kaggle_k26_adapt_market_v2.sh` | `k26.sh` | One run on Market-1501 of the variant frozen in k25. | yes |
| `kaggle_k27_tasks.sh` | `k27.sh` | CA-Jaccard baseline, analysis of why the merge works, token pruning of the adapted model. Two T4s. | yes |
| `kaggle_k28_fedavg.sh` | `k28.sh` | FedAvg baseline with the same backbone and recipe. Colab, one T4. | no |
| `kaggle_k29_fedavg_kaggle.sh` | `k29.sh` | The same FedAvg baseline on Kaggle, two T4s. | no |
| `kaggle_k30_oneshot_cal.sh` | `k30.sh` | Calibrated read-out of the one-merge reference. | yes |
| `kaggle_k31_check.sh` | `k31.sh` | Sanity check of the inputs of k30. | yes |
| `kaggle_k32_finish.sh` | `k32.sh` | CA-Jaccard on top of the calibrated distance, and the FedAvg round-5 model with per-camera normalisation. | yes |
| `kaggle_k33_today.sh` | `k33.sh` | An unlabelled site joins, pooled training, FedAvg on more seeds. | yes |
| `kaggle_k34_controls.sh` | `k34.sh` | k33 in a new order with two controls for joining: the site joins with its labels, and plain clusters. | yes |
| `kaggle_k35_controls_b.sh` | `k35.sh` | k34 with the order of the jobs changed. | yes |
| `kaggle_k36_two_sites.sh` | `k36.sh` | Two unlabelled sites join. Evaluation only. | yes |
| `colab_kc1.sh` | `kc1.sh` | Colab chain after the first few-round setting. One GPU. | no |
| `colab_kc2.sh` | `kc2.sh` | Rule C for the calibrated merge on new seeds. One GPU. | no |
