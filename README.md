# COMPACT-ReID

One-shot model merging and label-free site adaptation for person re-identification.

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/m-nobin/compact-reid/blob/main/notebooks/compact_reid_colab.ipynb)
[![Open in Kaggle](https://kaggle.com/static/images/open-in-kaggle.svg)](https://kaggle.com/kernels/welcome?src=https://github.com/m-nobin/compact-reid/blob/main/notebooks/compact_reid_kaggle.ipynb)

![Standard federated ReID next to one round with sites that have no labels](docs/figures/setting.png)

Federated ReID needs many communication rounds and identity labels at every site. Here each labelled site trains once and uploads once, and the server averages the weights once. A new site with no labels then calibrates and adapts the merged model on its own unlabelled images. The backbone is CLIP ViT-B/16 with the public CLIP-ReID weights, and every run used a free Kaggle or Colab GPU.

## Method

![Local training, calibration and adaptation](docs/figures/method.png)

1. **Merge-aware local training.** Each site splits a batch into four virtual camera groups and trains with a camera-aware triplet loss.
2. **One merge.** The server takes the equal-weight average of the site models.
3. **Site calibration.** The new site computes camera statistics and cross-camera cohort scores from 3,000 of its unlabelled images. Nothing is trained.
4. **Adaptation.** The new site builds pseudo-identities with k-reciprocal Jaccard distance and DBSCAN, then trains on them for three rounds of four epochs.
5. **Joining.** The adapted model goes back into the merge, so a site without labels still improves the shared model.

## Results

mAP / Rank-1 on targets the sites never saw, mean of three seeds. Settings were tuned on CUHK03-NP and run once on Market-1501.

| | CUHK03-NP | Market-1501 |
| --- | --- | --- |
| Merge of three sites | 43.9 / 43.7 | 68.6 / 84.8 |
| + site calibration | 54.0 / 55.5 | 78.0 / 90.9 |
| + adaptation | **72.2 / 74.0** | **85.8 / 93.5** |

With two source sites and the same backbone and recipe, Market-1501 mAP is 64.1 for one merge, 57.6 for FedAvg after five rounds and 55.5 for training on the pooled images. When a third site joins without labels, Market-1501 mAP goes from 62.7 to 70.5. With labels it reaches 69.2.

**Limits.** Market-1501 is the only held-out target. MSMT17 is used only through its public weights. With calibrated scores, the merge only matches pooled training.

## Run

Open a notebook with a badge above. On Kaggle, set the accelerator to GPU T4 x2 and turn the internet on. Run all cells, then start a run from a new cell:

```bash
!bash /kaggle/working/k11.sh   # Kaggle
!bash /content/work/k11.sh     # Colab
```

`k11.sh` trains the site models from CLIP and compares one merge with two and three rounds. [scripts/README.md](scripts/README.md) lists the other runs, and [results/](results/README.md) holds the logs behind every number.

## Credits

Checkpoints from [CLIP-ReID](https://github.com/Syliz517/CLIP-ReID). CA-Jaccard is re-implemented as a baseline. Datasets: Market-1501, CUHK03-NP, CUHK-SYSU. These datasets were collected without the consent of the people in them, so use them as benchmarks only.

Mohammad Nobinur, North South University. Code under the [MIT License](LICENSE).
