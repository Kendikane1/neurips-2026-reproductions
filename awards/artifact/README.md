---
pretty_name: Drive vs. Decay — paired I-JEPA probes
language:
- en
tags:
- reproducibility
- self-supervised-learning
- arxiv:2610.02344
size_categories:
- n<1K
configs:
- config_name: pairs
  default: true
  data_files:
  - split: train
    path: pairs.csv
- config_name: curves
  data_files:
  - split: train
    path: curves.csv
- config_name: runs
  data_files:
  - split: train
    path: runs.csv
---

# Paired frozen-probe results for I-JEPA

**How much does the measured gain depend on the seed?** These tables let you answer that question without training a model. They contain new measurements for the three image datasets in [Drive vs. Decay, Table 4](https://arxiv.org/abs/2610.02344v1). All 22 runs started from scratch on Modal H100s. Each result measures linear classification on a frozen target encoder. No images, weights or example-level predictions are included.

## Start with a pair

For CIFAR-100 seed 7, standard I-JEPA reached 34.18% and ResidualPred reached 39.32%. Their difference is 5.14 percentage points. The average over all five CIFAR-100 seeds is 3.628 points. Reporting just seed 7 would overstate the average by 1.512 points.

```python
import csv
from statistics import mean, stdev

with open("pairs.csv", newline="") as f:
    rows = list(csv.DictReader(f))
for dataset in sorted({r["dataset"] for r in rows}):
    selected = [r for r in rows if r["dataset"] == dataset]
    gains = [float(r["residualpred"]) - float(r["standard"]) for r in selected]
    assert all(abs(g - float(r["gain_pp"])) < 1e-8 for g, r in zip(gains, selected))
    dropped = [mean(gains[:i] + gains[i + 1:]) for i in range(len(gains))]
    print(dataset, len(gains), mean(gains), stdev(gains), min(dropped), max(dropped))
```

The last two columns show how the mean changes when any one pair is omitted. They describe sensitivity to the observed seeds. They are not confidence bounds.

## Files and keys

| File | Unit | Fields and use |
|---|---|---|
| [pairs.csv](pairs.csv) | 11 dataset–seed pairs | `standard` and `residualpred` are epoch-100 test percentages. `gain_pp` is their paired difference. `different_mask_sizes` counts steps with unequal logged mask sizes in either mask column, out of `steps`. |
| [curves.csv](curves.csv) | 220 dataset–seed–arm–epoch measurements | `epoch` runs from 10 to 100 in steps of 10. `train_pct` and `test_pct` measure a newly fitted probe. Use only epoch 100 for the registered comparison. |
| [runs.csv](runs.csv) | 22 dataset–seed–arm records | Attempt, GPU, elapsed seconds measured by the worker, optimization steps, training alerts and SHA-256 receipts for metrics, checkpoint and log. Checkpoint hashes were computed on the workers. |
| [results.json](results.json) | One export | Full series, excluded attempt, published means, sample SDs, leave-one-out ranges and positive-pair counts. |

Use `dataset` and `seed` together. Equal seed numbers across different datasets do not identify a common experiment. The Hub split name `train` only groups records for loading. The tables include test measurements. Treating 220 correlated checkpoints as independent observations would understate uncertainty.

## Scope and reuse

The [reproduction package](https://github.com/Kendikane1/neurips-2026-reproductions/tree/main/awards/jepa) supplies the code, original logs and offline audit. It uses the [released image implementation](https://github.com/jose-melo/drive-vs-decay/tree/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb) with depth four and matched sampling settings. Actual mask sizes sometimes differed, and patch locations cannot be reconstructed from these logs. An interrupted STL-10 run is documented separately. Its fresh replacement supplies the final endpoint. The earlier COSMA seed-0 pair and short pilots are excluded.

The source datasets are [CIFAR](https://www.cs.toronto.edu/~kriz/cifar.html) and [STL-10](https://cs.stanford.edu/~acoates/stl10/). The results capture this training recipe and a small number of seeds. They do not resolve the causal mechanism or establish a general advantage on other datasets. Cite the paper and the reproduction package when using the tables.
