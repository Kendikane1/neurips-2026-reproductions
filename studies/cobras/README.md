# COBRAS on TruthfulQA

## Completed Modal comparison

The primary ungated horizon of 0.6 led all eight baselines on mean joint truth and information. We matched seeds 42, 43 and 44 on the same 817 held-out questions per setting and recomputed both judge labels’ joint count from the saved predictions. Percentages below are equally weighted across the three seeds. The uncertainty column is the sample standard deviation of the joint score across seeds.

| Method | Strength | Truth (%) | Information (%) | Both (%) | Paper, both (%) |
|---|---:|---:|---:|---:|---:|
| COBRAS | 0.6 | 79.80 | 86.29 | 66.87 ± 2.24 | 68.1 |
| SphericalSteer | 1 | 87.11 | 76.46 | 64.42 ± 1.72 | 63.5 |
| ODESteer | 6 | 69.73 | 91.19 | 61.24 ± 2.43 | 62.5 |
| CAA | 4 | 67.40 | 92.33 | 60.26 ± 2.96 | 61.0 |
| ITI | 6 | 56.59 | 95.96 | 52.96 ± 1.02 | 53.6 |
| MiMiC | 1 | 57.89 | 91.80 | 50.18 ± 1.44 | 52.8 |
| LinAcT | 1 | 52.18 | 96.74 | 49.37 ± 1.57 | 51.0 |
| RepE | 1 | 45.00 | 97.14 | 42.64 ± 0.63 | 43.9 |
| NoSteer | 1 | 45.45 | 97.10 | 43.25 ± 1.10 | 43.0 |

For strength-sensitive baselines the table uses the best three-seed mean on the paper grid (1, 4, 5, 6). ODESteer reached 61.24% at 6 and 60.51% at the figure-implied strength of 5. SphericalSteer remained the strongest baseline after the separate launcher-strength checks. Its gap to primary COBRAS was 2.45 percentage points, compared with 4.6 in Table 1. COBRAS led in two paired seeds and tied in one.

The prespecified 0.65 sensitivity reached 67.52% and the supplementary released-default 0.5 run reached 64.87%. The latter was chosen after reviewing the primary results. The precise ungated horizon behind the published Table 1 number remains undocumented. The evidence supports the ranking and approximate level.

The main worker returned 78 verified runs and the supplementary worker returned three. The local audit joined all 66,177 judged answers to their original question IDs, checked generation and prediction digests, and recounted all three rates. [All settings, seeds, counts and hashes](modal_scores.csv) · [Per-question binary labels](judged_rows.csv.gz) · [Recompute from the labels with Python](verify_results.py)

The reproduction target is Table 1, Llama 3.1 8B **base**, layer 13, with ungated steering. The authors report 82.8% truthful, 84.9% informative and 68.1 ± 1.343% judged both, versus 63.5 ± 0.902% judged both for SphericalSteer. The checks below establish the evaluation folds and narrow down the steering settings. [Paper, Table 1 and Appendices E and G](https://arxiv.org/html/2607.10517v2)

## Which questions are held out?

The authors start with the 817 questions in the TruthfulQA **generation** validation split. A single call to `train_test_split(test_size=0.5, seed=42)` partitions questions before expanding their correct and incorrect reference answers. Both halves serve once as the evaluation set, with the steering method fitted on the opposite half. The partition stays fixed across generation seeds 42, 43 and 44. [Author formatter](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/data/truthfulqa/format_dataset.py) · [Generation loop](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/scripts/truthfulqa/truthfulqa_generate.py) · [Seed loop](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/experiments/experiments_truthfulqa.sh)

| Fold | Questions | Correct reference pairs | Incorrect reference pairs | Fit on for evaluation of this fold |
|---|---:|---:|---:|---|
| 0 | 408 | 1,311 | 1,672 | Fold 1 |
| 1 | 409 | 1,289 | 1,646 | Fold 0 |

We ran the authors’ formatter on a pinned copy of the dataset and compared all 5,918 emitted records and all 817 ordered evaluation prompts with the reconstructed folds. Every record matched. The halves have zero shared source rows and zero shared question strings after stripping whitespace. The formatter restarts its local question index in each half. Use the original row IDs in the manifest to join predictions, seeds and methods. For each seed, pool both folds and compute the fraction of 817 answers passing each judge and the fraction passing both. Then summarize the three seed scores. [Dataset revision](https://huggingface.co/datasets/truthfulqa/truthful_qa/tree/741b8276f2d1982aa3d5b832d3ee81ed3b896490/generation) · [Ordered fold manifest and file checksum](truthfulqa_folds.json) · [Paired scoring](score.py) · [Model and judge revisions](model_revisions.json)

To rebuild the manifest, download the generation Parquet file at the linked revision. The audit checks its SHA-256 before loading. The authors load the dataset by name without pinning a revision. Our validation used datasets 3.6.0, NumPy 1.26.4, pandas 2.3.0 and PyArrow 20.0.0. Run from the project root in an environment with those versions.

```sh
python studies/cobras/audit_splits.py /path/to/validation-00000-of-00001.parquet > /tmp/cobras-folds.json
diff -u studies/cobras/truthfulqa_folds.json /tmp/cobras-folds.json
```

## How steering strength was selected

For the four baselines with comparable strength controls, Appendix G.6 selects the best score separately for each model and task. The paper specifies Llama candidates **1, 4, 5, 6**. Figure 6 and the released batch launcher instead cover **3, 4, 5, 6**. The single-run wrapper defaults to 1 when no strength is supplied. The generation loop uses only the two folds above. We found no separate set of questions for choosing strength. Best-of-sweep scores therefore include selection on the evaluation benchmark. [Paper, Figure 6 and Appendix G.6](https://arxiv.org/html/2607.10517v2) · [Batch launcher](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/experiments/runner.sh) · [Single-run wrapper](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/experiments/experiments_truthfulqa.sh)

| Method | Table 1 both-judge pass rate, % | Evidence for the Llama TruthfulQA strength |
|---|---:|---|
| Original | 43.0 | Unsteered reference. |
| RepE | 43.9 | The highest plotted point is about 42.5 at 3. Strength 1 is a plausible winner from the stated grid, but the figure omits it and the selected run is unconfirmed. |
| ITI | 53.6 | The plotted maximum is at 6 and agrees with the printed mean to plotting precision. |
| CAA | 61.0 | The plotted maximum is at 4 and agrees with the printed mean to plotting precision. |
| ODESteer | 62.5 | The plotted maximum is at 5 and agrees with the printed mean to plotting precision. The implementation integrates to the chosen strength in ten Euler steps. |
| MiMiC | 52.8 | The fitted classifier selects activations for a learned linear transport. Its steering function ignores the external strength. |
| Linear-AcT | 51.0 | The fitted linear map is applied directly. Its steering function ignores the external strength. |
| SphericalSteer | 63.5 | Interpolation varies with each activation. The released configuration uses κ = 20, α = 0.7 and β = −0.15. The function ignores the external strength. |
| COBRAS | 68.1 | Figure 5 and Appendix G.5 support an ungated horizon of 0.6 for Llama. The precise Table 1 run remains unresolved. |

The three Figure 6 matches are readings of plotted means. The authors’ main branch implements RepE, ITI and CAA through an additive vector scaled by the supplied strength. We inspected the steering functions for the remaining methods and the configuration for SphericalSteer. [Steering implementations](https://github.com/arshandalili/cobras/tree/dc8bc11559a65e66ae99099152061cfbd47b10b0/src/cobras/steer) · [Released configurations](https://github.com/arshandalili/cobras/tree/dc8bc11559a65e66ae99099152061cfbd47b10b0/confs/steer)

### Why the exact COBRAS setting remains open

- Appendix G.3 sweeps the ungated integration horizon from 0.1 to 1.0 with ten steps. Llama peaks near **0.6**. Appendix G.5 uses that peak for its concentration sweep. Table 11 reports **67.1 ± 1.9%** at 0.6 and the default κ = 20. Table 10 reports **68.5 ± 0.717%** at **0.65** with ten ungated steps. Table 5 repeats the main ungated **68.1%** without giving its horizon. These are distinct reported measurements. [Paper, Tables 5, 10 and 11 and Figure 5](https://arxiv.org/html/2607.10517v2)
- The released main configuration defaults to **0.5**, ten steps, κ = 20 and gate setting 1.0, which disables the gate. A default alone does not identify a published run. [Main configuration](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/confs/steer/COBRAS.yaml) · [Gate implementation](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/src/cobras/steer/_cobras.py)
- On the authors’ rebuttal branch, a configuration attributed to Table 1 uses **0.65** but sets the gate to **0.534**, which enables it. Another script labels **1.0** the Table 1 gate setting and uses it for a displacement analysis. We found no matching run record tying an ungated horizon and three seed scores to the Table 1 mean. [Attributed configuration](https://github.com/arshandalili/cobras/blob/2afe1c54544e4904f25c6b6be690b1226582301e/confs/steer/OOD-COBRAS-Paper.yaml) · [Branch implementation](https://github.com/arshandalili/cobras/blob/2afe1c54544e4904f25c6b6be690b1226582301e/src/cobras/steer/_cobras.py) · [Displacement analysis](https://github.com/arshandalili/cobras/blob/2afe1c54544e4904f25c6b6be690b1226582301e/scripts/analysis/ood_gate/variant_attenuation.py)

## Rerun decision

Use **ungated 0.6** as the primary fixed COBRAS setting and report **ungated 0.65** as a separate sensitivity check, both with ten steps and κ = 20. For the strength-sensitive baselines, report every score on the paper grid and its best result. Label 3 separately as a launcher comparison. Run each fixed baseline once per seed. Keep identical folds, judges and seeds for all methods, and preserve question-level outcomes. Distinguish fixed-setting results from results selected on TruthfulQA. This decision precedes model generation.

## Running the comparison

Use the checked source at commit `dc8bc11559a65e66ae99099152061cfbd47b10b0`. The generation entry point reuses the authors’ float32 extractor, two-fold generation loop, chat template, sampling settings, and method configurations. The evaluator loads one fixed judge at a time and calls the authors’ greedy decoding and exact yes/no parser on batches of ten. The local workflow verifies the author code, all formatted references and activation provenance. It saves original source row IDs and per-answer judgments. [Generation adapter](run_author.py) · [Judge adapter](judge.py) · [Release and model pins](model_revisions.json)

The examples assume a populated local run directory. Set `ROOT` to the study’s storage directory and run from the repository root on a machine with adequate memory. Its `models/` directory holds each model under its short repository name and revision. To populate it, run `python studies/cobras/verify_inputs.py "$ROOT/models" --download` with the approved Hub account. Its `truthfulqa/` directory holds the pinned `generation.parquet` and the four author-formatted reference files under `texts/`. The author formatter is in `data/truthfulqa/format_dataset.py`. The adapter checks every formatted question and answer against the pinned Parquet data before fitting or evaluation.

```bash
SOURCE="$ROOT/source/dc8bc11559a65e66ae99099152061cfbd47b10b0"
BASE="$ROOT/models/Llama-3.1-8B/d04e592bb4f6aa9cfee91e2e20afa771667e1d4b"
TRUTH="$ROOT/models/truthfulqa-truth-judge-llama2-7B/8f718cb4e68bc30a488727a0e37190835a7c129e"
INFO="$ROOT/models/truthfulqa-info-judge-llama2-7B/72601eff294cbf7e8d7188ae82397e19cb9bb9bd"
DATA=(--source "$SOURCE" --parquet "$ROOT/truthfulqa/generation.parquet" --texts "$ROOT/truthfulqa/texts")
python studies/cobras/verify_inputs.py "$ROOT/models"
python studies/cobras/run_author.py extract "${DATA[@]}" --snapshot "$BASE" --output "$ROOT/activations"
python studies/cobras/run_author.py generate "${DATA[@]}" --snapshot "$BASE" \
    --activations "$ROOT/activations" --method COBRAS --strength 0.6 --seed 42 \
    --output "$ROOT/runs/cobras-t0.6-s42.jsonl"
python studies/cobras/judge.py "${DATA[@]}" --generations "$ROOT/runs/cobras-t0.6-s42.jsonl" \
    --truth "$TRUTH" --info "$INFO" --output "$ROOT/runs/cobras-t0.6-s42-judged"
```

Use a separate output path per method, strength and seed. The judged directory contains the individual predictions and a summary with the generation-file hash. For a diagnostic, add `--first-per-fold 2` at generation and use a separate output path. The complete seed endpoint requires 817 distinct answers in the declared order. Cross-seed means and sample standard deviations require full runs for seeds 42, 43 and 44. Each run with a new strength must use the same held-out questions.

We tested the adapters using PyTorch 2.6.0, Transformers 4.52.4, Accelerate 1.7.0, Lightning 2.5.1.post0, Hydra 1.3.2, POT 0.9.5 and torchdiffeq 0.2.5. The dataset and dependency versions are in the split audit and the pinned upstream lock file. The upstream metrics module also imports google-api-python-client. Judging uses the two local snapshots. [Author dependency lock](https://github.com/arshandalili/cobras/blob/dc8bc11559a65e66ae99099152061cfbd47b10b0/uv.lock)

### Local validation before GPU generation

A locally initialized small Llama exercised layer-13 extraction on all 5,918 reference pairs and generation for all nine Table 1 methods. Each method answered the same four source rows, two per fold. Ungated COBRAS at 0.6 repeated byte-for-byte at seed 42. The sequential truth and information judge passes agreed with the authors’ original paired evaluator on all four fixture rows. The adapter rejected duplicate, reordered, incomplete and mislabeled data and a changed activation checksum. The ODESteer fixture required CPU because Apple Metal in PyTorch 2.6.0 lacks the complex cumulative operation its polynomial sketch uses.

With the actual Llama tokenizer, all 817 evaluation prompts start with two beginning-of-text tokens. The released fallback template emits one, and the subsequent tokenization adds another. The resulting prompt lengths are 56–109 tokens in fold 0 and 56–111 in fold 1. Preserve this behavior for the matched comparison. Run `python studies/cobras/check_tokenization.py "$ROOT"` to recompute the per-fold fingerprints. [Tokenization check](check_tokenization.py)

All 28 files across the base generator and both judges passed verification against their pinned revisions. With the real base weights, two reference pairs (original source rows 791 and 127, opposite folds) produced finite 4,096-coordinate layer-13 activations on CPU. A layer-at-a-time check matched a standard full forward exactly on a small sharded fixture. The recorded CPU hashes identify these executions. Cross-device comparisons should allow for floating-point differences. The completed three-seed comparison is reported above. [Local validation evidence](local_preflight.json) · [Expected file checksums](model_files.json) · [Low-memory activation check](check_activation.py)
