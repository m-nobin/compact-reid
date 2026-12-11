# Results

Logs and result files of the runs, as the Kaggle and Colab sessions wrote them. Model weights, image caches and saved
features are not here.

| Folder | Scripts | What it holds | Used in the paper for |
| --- | --- | --- | --- |
| `pilot2/colab_seed0/` | pilot 2 notebook | Cross-dataset baselines, composed teacher, token pruning, students, first weight averages. Seed 0. | Rows of the table of ideas that did not work (bridges, students, merge rules) |
| `pilot2/kaggle_seeds1-4/` | pilot 3 scripts (not kept) | The same stages on seeds 1 to 4, our own site models, merge weights chosen without labels | The same table (label-free choice of merge weights) |
| `e13_e14/` | k10 to k26, Colab runs | Merge-aware local training, the confirmation on Market-1501, site calibration, calibration inside the network, site soups, label-free adaptation | The table that follows one model through each step, and the figures on calibration and adaptation |
| `tasks_2_3_4/` | k27 to k32 | CA-Jaccard baseline, analysis of the merge, token pruning of the adapted model, FedAvg baseline | The table of clustering distances and the FedAvg row |
| `k33_k36/` | k33 to k36 | An unlabelled site joins, pooled training, FedAvg on more seeds, controls for joining, two unlabelled sites | The joining table, the pooled and FedAvg rows |
| `offline/` | `tools/calib_lab*.py`, `tools/confirm_cohort.py` | Site calibration worked out on saved features, CPU only | The frozen calibration setting |

`pilot2/WHERE_EACH_NUMBER_COMES_FROM.txt` maps the numbers of the first pilots to files. It names the archives that
were saved at the time; the unpacked folders are the two above.

## File types

- `e13/<run>/v2_results.json`: the read-outs of one evaluation (plain, with camera statistics, with cohort
  normalisation), mAP and Rank-1.
- `e13/<run>/train_*.json` and `*.log.jsonl`: one site training run, with the loss and the home accuracy per epoch.
- `logs/<run>.log`: the console output of the run.

Where the same run appears in two batches, the later file replaced the earlier one. The earlier version is in the git
history of that path.

## Conventions

- mAP / Rank-1 in percent, single query, no re-ranking.
- CUHK03-NP (detected) was the development target. Settings were chosen there, frozen, and run once on Market-1501.
- Target labels are read only to score the test split. Lines marked `diag` read the labels of the CUHK03-NP train split
  to report cluster quality. They do not feed back into training.
