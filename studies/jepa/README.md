# Drive vs. Decay

The selected claim compares the frozen linear-probe test accuracy of standard I-JEPA and ResidualPred after 100 epochs on three image datasets. [Paper](https://arxiv.org/abs/2610.02344v1) · [Pinned author implementation](https://github.com/jose-melo/drive-vs-decay/tree/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb)

## Complete Modal panel

[Explore the 22 Modal runs](../../awards/jepa/README.md) · [Reusable measurements](../../awards/artifact/README.md)

The additional CIFAR-10 seed-0 pair scored 63.85% → 68.06% on Modal. Using this pair gives a three-seed average of 64.47% → 67.44% (+2.98 points). The original comparison below used COSMA for this one pair. The other ten pairs are shared. The two panels therefore overlap and should be analysed separately.

## Original mixed-platform results

**ResidualPred improved frozen test accuracy in all 11 matched seed pairs.** The experiment covers all three Table 4 image datasets. The direction and approximate size of the effect reproduced. The point estimates differ, most visibly on STL-10 where the gain was 1.12 percentage points larger than the paper's.

| Dataset | Seeds | Standard (%) | ResidualPred (%) | Paired gain (pp) | Paper gain (pp) |
|---|---|---:|---:|---:|---:|
| CIFAR-10 | 0, 1, 2 | 64.43 ± 1.45 | 67.87 ± 1.30 | +3.44 ± 2.46 | +4.06 |
| CIFAR-100 | 0, 7, 42, 123, 314 | 37.07 ± 1.76 | 40.70 ± 0.97 | +3.63 ± 0.95 | +4.02 |
| STL-10 | 0, 1, 2 | 71.67 ± 0.77 | 76.85 ± 1.71 | +5.18 ± 1.56 | +4.06 |

Each entry uses the epoch-100 test score. The spread is the sample standard deviation across seeds. For gains we subtract standard from ResidualPred within seed before computing the mean and SD. Each mean gain exceeds the larger of its two arm SDs and the observed accuracy ranges are disjoint. The registered falsification check was not triggered. Three or five pairs give a limited view of seed sensitivity. For example, the CIFAR-10 gains ranged from 0.76 to 5.60 points.

[Fresh per-seed scores](fresh_results.json) · [Author records](author_records.json) · [Author record extraction](score.py) · [Fresh score aggregation](summarize_fresh.py)

### How closely were the runs paired?

We held the source revision, encoder architecture, dataset split, seed, mask policy, optimization schedule and probe procedure fixed within each pair. Both methods used the released launcher with depth four and context mask scale 0.8–0.9. CIFAR uses 32-pixel inputs with 4-pixel patches, STL-10 uses 96-pixel inputs with 8-pixel patches. Each arm trained from scratch on one H100 with batch size 128. The linear probe evaluates the frozen exponential-moving-average target encoder every ten epochs. We used the final score regardless of earlier peaks.

The sampled masks were **not identical throughout training**. The per-batch logs show different mask sizes at 834–888 of 39,000 steps in the two Modal CIFAR-10 pairs, 656–854 of 39,000 on CIFAR-100 and 1,763–2,324 of 82,000 on STL-10. The logs do not establish identical patch locations even at equal sizes. This supports a comparison under the authors’ sampling policy. It cannot isolate a predictor change under exact replay of every minibatch and mask.

### Audit the evidence offline

Download [the execution archive](modal_evidence.zip) and keep it beside the scripts in this directory. It contains the 20 successful Modal runs, the interrupted STL-10 attempt, the launchers and the three source configurations. Its SHA-256 is `396e476bb4c3eaa048d75e56d1b0250952b466121947e57509431321f8cea575`. Two earlier CIFAR-10 seed-0 jobs ran on COSMA and have separate [standard](cifar10_standard_seed0.json) and [ResidualPred](cifar10_residualpred_seed0.json) receipts. The first six Modal results include CIFAR-100 seed 0, which is counted once in the complete dataset summary.

Run these commands from the repository root with Python 3.11 and assertions enabled. The first command prints the scores for all 22 endpoints. The second checks the Modal logs, losses, mask counts, hashes, configurations, probe results and agreement with the committed summary. Neither command launches training.

```sh
python3 studies/jepa/summarize_fresh.py
python3 studies/jepa/check_evidence.py
```

[First six Modal receipts](modal_six_verified.json) · [CIFAR-100 verification](modal_cifar100_verified.json) · [STL-10 verification](modal_stl10_verified.json) · [Offline checker](check_evidence.py)

Each Modal worker opened the epoch-100 checkpoint, checked the target encoder, and compared its SHA-256 before and after copying. We checked the stored sizes and metrics against the receipts. The archive omits model weights, so its offline checks do not rerun the probe from the checkpoint. The public COSMA receipts also do not support a per-step mask comparison.

### Interruptions and exclusions

The [one-epoch CIFAR-100 check](modal_cifar100_pilot.json) and [three-epoch STL-10 timing run](modal_stl10_pilot.json) were excluded. On STL-10, Modal preempted the seed-2 ResidualPred worker during epoch 84. The final complete saved evaluation was epoch 80. The automatic restart stopped at the existing-directory guard. The original batch therefore returned an error even though five endpoints succeeded. We kept the partial files in `stl-s2-01` and ran only the missing method from epoch 1 in `stl-s2-02` with unchanged settings. The final comparison uses the uninterrupted replacement because the authors' checkpoint omits random-generator state.

## Training protocol

On CIFAR-10, the fresh paired check exercised the released trainer’s real loss, backward pass and optimizer update once per method. Both arms received the same four augmented images and masks, started with identical patch-embedding weights and used the same learning rate and weight decay. Encoder weights changed in both arms. This reduced CPU check uses FP32, a single matched batch, and skips initialization diagnostics. It produces no accuracy estimate. [Training-step evidence](paired_training_check.json) · [Code](check_training.py)

The full training job invokes the authors’ CIFAR-10 launcher. It uses ViT-Small, predictor depth four, batch size 128, a context-mask scale of 0.8–0.9, and the 100-epoch schedule. The epoch-100 probe uses the frozen exponential-moving-average target encoder, mean-pools its normalized patch features and standardizes them using the training split. It trains a linear classifier for 50 epochs with SGD, initial learning rate 0.1, momentum 0.9, weight decay 0.0001 and cosine decay. [Batch job and endpoint checks](cifar10-standard.sbatch)

## Dataset preparation

CIFAR-10 and CIFAR-100 each use 50,000 training images and 10,000 test images. STL-10 pretraining uses the 5,000 labeled training images and 100,000 unlabeled images. Its linear probe uses the labeled training set and the separate 8,000-image test split. The data check verifies the original torchvision archives and their split files. [Verified split sizes and hashes](dataset_inputs.json) · [Dataset checker](check_datasets.py)
