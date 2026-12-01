# Drive vs. Decay

The selected claim compares the frozen linear-probe test accuracy of standard I-JEPA and ResidualPred after 100 epochs on three image datasets. [Paper](https://arxiv.org/abs/2610.02344v1) · [Pinned author implementation](https://github.com/jose-melo/drive-vs-decay/tree/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb)

## What has been measured

| Dataset | Paired author seeds | Standard accuracy | ResidualPred accuracy | Mean gain |
|---|---|---:|---:|---:|
| CIFAR-10 | 0, 1, 2 | 64.55 ± 1.71% | 68.61 ± 0.59% | 4.06 pp |
| CIFAR-100 | 0, 7, 42, 123, 314 | 36.83 ± 1.49% | 40.85 ± 0.66% | 4.02 pp |
| STL-10 | 0, 1, 2 | 71.25 ± 1.14% | 75.31 ± 0.78% | 4.06 pp |

These means and sample standard deviations come from re-reading 22 released epoch-100 records. All fresh epoch-100 endpoints are pending. [Archived per-seed readings](author_records.json) · [Extraction script](score.py)

## Fresh training

On CIFAR-10, the fresh paired check exercised the released trainer’s real loss, backward pass and optimizer update once per method. Both arms received the same four augmented images and masks, started with identical patch-embedding weights and used the same learning rate and weight decay. Encoder weights changed in both arms. This reduced CPU check uses FP32, a single matched batch, and skips initialization diagnostics. It produces no accuracy estimate. [Training-step evidence](paired_training_check.json) · [Code](check_training.py)

The full training job invokes the authors’ CIFAR-10 launcher. It uses ViT-Small, predictor depth four, batch size 128, a context-mask scale of 0.8–0.9, and the 100-epoch schedule. The epoch-100 probe uses the frozen exponential-moving-average target encoder, mean-pools its normalized patch features and standardizes them using the training split. It trains a linear classifier for 50 epochs with SGD, initial learning rate 0.1, momentum 0.9, weight decay 0.0001 and cosine decay. [Batch job and endpoint checks](cifar10-standard.sbatch)

The first allocation covers the standard arm at seed 0. A successful endpoint requires the resolved model configuration, a readable epoch-100 target checkpoint, and the epoch-100 test result. Even a completed training process can have a missing probe because the original trainer catches probe exceptions. An interrupted run must retain its last valid checkpoint and logs. The authors’ resume path omits random-generator state and can fall back to epoch zero after a load error. An uninterrupted run provides the cleanest initial measurement.

## Dataset preparation

CIFAR-10 and CIFAR-100 each use 50,000 training images and 10,000 test images. STL-10 pretraining uses the 5,000 labeled training images and 100,000 unlabeled images. Its linear probe uses the labeled training set and the separate 8,000-image test split. The data check verifies the original torchvision archives and their split files. [Verified split sizes and hashes](dataset_inputs.json) · [Dataset checker](check_datasets.py)
