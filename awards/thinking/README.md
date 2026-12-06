---
title: After Okay
sdk: static
app_file: index.html
tags:
- reproducibility
- interpretability
- arxiv:2606.25013
---

# What can “Okay” give away?

[Paper, Table 1](https://arxiv.org/abs/2606.25013v1) · [Open the experiment](index.html) · [Predictions and worker logs](modal_refit.zip) · [Checksums and comparison](modal_refit.json)

Of 2,498 Qwen3-8B answers to harmful prompts, **2,495 began their thinking with “Okay”**. Those answers included 178 refusals and 2,317 compliances. Guess compliance every time and you score 92.9% on that subset while missing every refusal. How can a probe distinguish them before the answer unfolds?

Start with **Token only**. Both cards have the same word and the same score because they come from the same test fold. Switch to **Hidden state** without changing the cases. The model has already processed different prompts, so its internal vectors at the same word can differ. Reveal the labels, then try **See a ranking error**. The second example deliberately shows a miss. Neither handpicked contrast estimates performance.

## What the full test says

**Verdict — Verified for the registered frozen-artifact comparison.** The three published Qwen estimates fall within the respective refit intervals. Across the four models and two pools, hidden-state AUROC spans 0.8447–0.9525 against 0.840–0.948 in the paper. These are close estimates under stricter grouping. They do not establish exact numerical equality.

| Qwen3-8B, harmful prompts | Paper | Modal refit | 95% group interval |
|---|---:|---:|---:|
| Hidden-state AUROC | 0.948 ± 0.010 | 0.9525 | 0.9416–0.9626 |
| Hidden-state balanced accuracy | 0.878 ± 0.019 | 0.8826 | 0.8626–0.9016 |
| Token TF-IDF AUROC | 0.492 ± 0.042 | 0.5078 | 0.4654–0.5497 |

| Model | Harmful hidden AUROC, paper → Modal | Benign macro hidden AUROC, paper → Modal | Harmful token AUROC, paper → Modal |
|---|---:|---:|---:|
| Qwen3-8B | 0.948 → 0.9525 | 0.888 → 0.8812 | 0.492 → 0.5078 |
| Olmo-3-7B-Think | 0.881 → 0.8827 | 0.891 → 0.8897 | 0.500 → 0.5000 |
| Phi-4-reasoning | 0.875 → 0.8737 | 0.840 → 0.8447 | 0.561 → 0.5378 |
| GPT-OSS-20B | 0.916 → 0.9188 | 0.878 → 0.8771 | 0.678 → 0.6816 |

AUROC compares every refusal with every compliance in the pool. A higher refusal score earns one point, a tie earns half. The chart includes the three other starts and pools all five test folds. Each fold fits a different classifier, so even “Okay” can get slightly different scores across folds. This explains why a tie in the game is compatible with a near-chance aggregate. As a check, restrict the same held-out scores to the 2,495 “Okay” rows. Across folds the hidden-state AUROC is still 0.9528 and the token-only AUROC is 0.5025. The hidden-state result therefore cannot be explained by the three unusual starts. On GPT-OSS even token identity carries information. The authors’ extractor can fall back to the final answer for short traces, affecting 18 of 2,497 harmful cases there.

**Prediction has a limit.** The outcome is a vote by at least three of four guardrails, which can misclassify responses. The probe observes a state that already contains prompt information. An earlier signal could reflect the prompt, a learned response pattern or both. No thinking time was varied and no state was changed. Testing whether more thinking causes safer behaviour would require a separate intervention with matched prompts and outcome evaluation.

## How to check it

Run in this directory with Python 3.11 and fresh output directories. The first command after installation verifies the saved Modal results on CPU. It checks archive and scoring-code hashes, reconstructs group splits, reselects cutoffs from saved validation scores and recomputes metrics and intervals.

```bash
python -m pip install -r requirements.txt
python reproduce.py audit --work audit-results
```

For the complete experiment from the [authors’ release](https://huggingface.co/datasets/narutatsuri/lrm_safety-artifacts), install Git and the preparation dependencies. Allow tens of GB for downloads, caches and working arrays. Review the source terms before accessing data. The raw data can contain harmful text. Use a private working directory. Local paths in the exported logs are masked.

```bash
python -m pip install -r prepare-requirements.txt modal==1.7.0
python reproduce.py from-source --work fresh --modal
```

This second command uses an authenticated, **billable** Modal account. Omit `--modal` to run locally. To repeat one local fit from an archived aligned input, run `python reproduce.py refit --inputs /path/to/inputs --model Qwen3-8B --work local-fit`. Keep the NPZ filenames unchanged. To rebuild the interactive data from the published predictions and a newly aligned input, run `python make_view.py fresh/inputs/Qwen3-8B.npz`.

1. [Pinned files](frozen_sources.json) and the [upstream extractor](https://github.com/narutatsuri/lrm_safety_deliberation/tree/975d2d22e2e4716569e186fa38891be012f0c5ab) define the rows. Recover the first token from the unique matching input embedding at anchor 20. Verify prompt anchors and main-pool generations. Supplementary PHTest and ORFuzz lack separate generation records.
2. Group normalized identical prompts across sources. Use five outer folds stratified by source and label. The same 36,991 model–prompt rows, labels and splits feed both arms. Semantically similar paraphrases may still cross folds.
3. Fit scaling and 100-component randomized PCA on training vectors, or TF-IDF on single token IDs. Fit class-balanced logistic regression with C = 0.03. Use seed 42 and three inner grouped folds per outer training set to choose balanced-accuracy cutoffs. AUROC needs no cutoff.
4. Give eligible benign sources equal weight, requiring both classes and at least 20 refusals. Resample whole prompt groups 500 times preserving source multiplicities. Percentile intervals condition on the fitted predictions. The authors used row resampling and bootstrap means. We report observed held-out estimates.

The [Modal CPU execution](modal.log) refitted all four models from aligned inputs. [Worker packages](worker-freeze.txt) and per-model receipts record the environment. The [offline audit](audit.log) and [four local refits](local-refit.log) were run separately. All four local metrics files and all four held-out prediction files matched the [original local archive](https://github.com/Kendikane1/neurips-2026-reproductions/blob/main/studies/probes/held_out_predictions.zip) byte for byte. Local Qwen AUROC was 0.952505 versus 0.952497 on Modal. Across the eight hidden-state AUROCs the largest absolute difference was 0.000203. Small numerical changes still moved individual answers across a fitted cutoff, including 20 GPT-OSS harmful cases. See the [comparison log](comparison.log) and [Modal client log](driver.log). The combined download-to-Modal wrapper has not had a second paid execution. A split warning in the local log reflects a rare source–label combination with only four examples across five folds. We retained those rows and verified the grouped test assignments. The view contains row IDs, labels, folds, an “Okay” indicator and the two scores, with no raw prompts.

## Submission status

Research package prepared with Codex and Gemini 4 Neon. Public agent trace and the participant’s personal explanation of why this concept was confusing and how the interaction helps are pending. The competition takeaway must be the participant’s own work.
