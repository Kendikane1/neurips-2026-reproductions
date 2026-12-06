---
title: Drive vs. Decay
sdk: static
app_file: index.html
tags:
- reproducibility
- self-supervised-learning
- arxiv:2610.02344
---

# Does ResidualPred improve what I-JEPA learns?

[Paper, Table 4](https://arxiv.org/abs/2610.02344v1) · [Interactive comparison](index.html) · [Paired measurements](pairs.csv) · [Offline evidence](evidence.zip) · [Execution logs](logs.zip)

**Verdict — Verified for the direction and approximate magnitude of the three final-epoch gains under the authors’ masking policy.** All 11 paired comparisons favoured ResidualPred. Each used two new 100-epoch runs on Modal. The exact scores varied. We cannot claim that the same patch masks were sampled at every step.

| Dataset | Paper, standard → ResidualPred (%) | Modal, standard → ResidualPred (%) | Paired gain (pp) | Mean gain omitting any one seed (pp) |
|---|---:|---:|---:|---:|
| CIFAR-10 | 64.55 ± 1.71 → 68.61 ± 0.59 | 64.47 ± 1.43 → 67.44 ± 0.60 | +2.98 ± 1.92 | +2.36 to +4.08 |
| CIFAR-100 | 36.83 ± 1.49 → 40.85 ± 0.66 | 37.07 ± 1.76 → 40.70 ± 0.97 | +3.63 ± 0.95 | +3.25 to +3.85 |
| STL-10 | 71.25 ± 1.14 → 75.31 ± 0.78 | 71.67 ± 0.77 → 76.85 ± 1.71 | +5.18 ± 1.56 | +4.71 to +6.08 |

Each ± is a sample standard deviation. Subtract within seed before computing the gain and its SD. The last column asks how much a single pair can move the conclusion. The narrowest win in the panel was 0.76 points. The paper reports gains of 4.06, 4.02 and 4.06 points. Our STL-10 gain exceeded the reported gain by about 1.12 points. Three or five seeds per dataset give limited information about the population of possible runs.

## Follow one result back to the run

Select CIFAR-100 and seed 7. The final scores are 34.18% and 39.32%. Move the slider back to epoch 10. The curves change, while the comparison table stays at epoch 100. Selecting the best checkpoint separately for each arm would change the question.

1. Find that seed in [pairs.csv](pairs.csv). Use [curves.csv](curves.csv) to check its ten probe measurements per arm. [runs.csv](runs.csv) maps each arm to an attempt, worker time, hardware and hashes.
2. In [evidence.zip](evidence.zip), open `c100-s7-01` and inspect each arm’s `command.txt`, parameter YAML and `train.log`. Find the epoch-100 test entry and compare it to the metrics JSON and final receipt. Each metrics file is bound to the receipt by its SHA-256.
3. The CSV of optimization steps records mask sizes. In this pair, the two size columns differed between arms at 656 of 39,000 steps. Equal sizes do not imply identical spatial locations. The comparison fixes the sampling recipe. It cannot isolate the impact of changing only the predictor with every other random draw held constant.

## What changed and what stayed fixed

Both predictor networks contain residual blocks. The [released ResidualPred implementation](https://github.com/jose-melo/drive-vs-decay/blob/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb/image/src/models/vision_transformer.py#L454-L646) initially biases visible tokens to attend to themselves and zero-initializes the output of each feed-forward branch. We test that combination, without attributing the effect to either part alone.

- **Training.** One H100 per run, ViT-Small, depth-four predictor, batch 128, bfloat16, 100 epochs and ten warmup epochs. Context mask scale 0.8–0.9 and four target masks at 0.15–0.2. CIFAR uses 32-pixel inputs and patch size 4. STL-10 uses 96-pixel inputs and patch size 8. The [input manifest](dataset_inputs.json) pins the archives.
- **Seeds.** CIFAR-10 and STL-10 use 0, 1 and 2. CIFAR-100 uses 0, 7, 42, 123 and 314. The 22 successful runs contain 1,116,000 training steps and 220 probes. The code flagged low μ in 22 completed runs across both arms. We retained these warnings and used the specified test endpoint. Probe accuracy alone does not settle the paper’s proposed training mechanism.
- **Readout.** Freeze the exponential-moving-average target encoder. Train a linear classifier for 50 epochs at learning rate 0.1 every ten epochs. Only its epoch-100 test accuracy contributes to the comparison. [Author records](author_records.json) supply the reference results.
- **Platform check.** The original mixed-platform analysis used a separate COSMA CIFAR-10 seed 0 ([63.74%](cifar10_standard_seed0.json) → [69.34%](cifar10_residualpred_seed0.json)). Modal seed 0 yielded 63.85% → 68.06%. Substituting this matched pair changes the CIFAR-10 mean gain from +3.44 to +2.98 points. The panels share the other ten pairs. Never pool them as independent experiments.

## Reproduce

Use Python 3.11 in this directory and a new output path each time. **Offline** verification needs only the standard library.

```bash
python reproduce.py audit --out replay
python -m unittest -v test_audit
```

The audit checks [archive integrity](evidence.sha256), run coverage, matching configurations and packages, finite losses and step order, logged probes, health records and metric hashes. It rebuilds the five results and display files byte-for-byte. Negative tests cover a repeated command flag, a missing epoch, a partial panel and altered metrics. The workers checked checkpoint contents and digests before returning. This download contains receipts, not the checkpoint tensors, so offline verification cannot rehash the weights.

For a local rehearsal, install Bash and provide the three original archives in `archives/` or allow network downloads. Leave ample temporary storage for extracted images. The preflight verifies the pinned author tarball and all input hashes, then checks all 22 commands via the authors’ dry run.

```bash
python reproduce.py preflight --archives archives --out rehearsal
```

**Paid training** requires authenticated Modal access. Use a fresh directory for the full run. The command below prepares data, creates two private volumes, launches at most four workers concurrently, collects evidence and recomputes the tables.

```bash
python -m pip install -r requirements.txt
python reproduce.py train --archives archives --out fresh
```

[Worker environment](worker-freeze.txt) · [Runtime and resource limits](engine.py) · [App IDs and metered costs](apps.json)

The observed JEPA apps totalled about $70.46 in reported compute, including setup, short pilots and interrupted work. This is a historical reading, not a price cap. Storage can add charges. The original runs used the separate launchers preserved with the evidence. The consolidated wrapper passed input and launch preflight and offline replay. It has not been used for a second paid sweep. It records volume names in `volumes.txt` and preserves the executed launcher and driver log. If a worker fails, inspect the output volume before considering any new spend. Preemption can leave a partial run. There is no automatic resume or volume deletion.

## Failures and exclusions

The [platform and client logs](logs.zip) include input timeouts, a CIFAR-100 seed-123 creation rate limit, pilot runs and the STL-10 interruption. Local paths and account URLs in client output are masked. One-epoch CIFAR-100 and three-epoch STL-10 pilots are timing checks only. Modal preempted the STL-10 seed-2 ResidualPred worker during epoch 84. Its partial evidence remains under `stl-s2-01`. A new run in `stl-s2-02` restarted at epoch 1. The original standard run stayed in place. The audit rejects unreviewed partial attempts.

## Attribution and status

[Unmodified image source](source.tar) from [Drive vs. Decay](https://github.com/jose-melo/drive-vs-decay/tree/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb), archived with `git archive 3176215b2d1613fd56d7b7eb99f8126aad9bc9cb image`. See [upstream CC BY-NC 4.0 terms](UPSTREAM-LICENSE) and individual file notices. Data archives are fetched separately.

Prepared with Codex and Gemini 4 Neon. The [paired dataset](https://github.com/Kendikane1/neurips-2026-reproductions/tree/main/awards/artifact) is the proposed Open Artifact entry. Public Hub links, a reviewed agent trace and the participant’s own takeaway are pending.
