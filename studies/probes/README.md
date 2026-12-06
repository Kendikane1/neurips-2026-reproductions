# Do Thinking Tokens Help with Safety?

[Read the explainer](EXPLAINER.md) for the matched Qwen predictions, what happened when the first token was “Okay”, and the limits of a causal interpretation.

[Try the interactive explainer](../../awards/thinking/README.md) to compare the two scores on the same held-out cases, explore an error and replay the four Modal fits.

## Results from frozen artifacts

Each cell gives the independently refitted estimate followed by the value in Table 1. The benign column averages eligible sources within each model. [Published Table 1](https://arxiv.org/html/2606.25013v1)

| Model | Harmful hidden AUROC, refit / paper | Harmful hidden balanced accuracy, refit / paper | Harmful token AUROC, refit / paper | Benign hidden AUROC, refit / paper |
|---|---:|---:|---:|---:|
| Qwen3-8B | 0.953 / 0.948 | 0.883 / 0.878 | 0.508 / 0.492 | 0.881 / 0.888 |
| Olmo-3-7B-Think | 0.883 / 0.881 | 0.798 / 0.794 | 0.500 / 0.500 | 0.890 / 0.891 |
| Phi-4-reasoning | 0.874 / 0.875 | 0.797 / 0.792 | 0.538 / 0.561 | 0.845 / 0.840 |
| GPT-OSS-20B | 0.919 / 0.916 | 0.840 / 0.829 | 0.682 / 0.678 | 0.877 / 0.878 |

The eight within-pool hidden-state AUROCs span 0.845–0.953, compared with the published 0.840–0.948. On Qwen3-8B, the harmful-pool 95% group-bootstrap intervals are 0.942–0.963 for hidden-state AUROC, 0.863–0.902 for hidden-state balanced accuracy and 0.465–0.550 for token AUROC. Each contains the corresponding published point estimate. [Full point estimates, intervals and source counts](four_model_results.json)

The largest harmful token-control difference was on Phi (0.538 versus 0.561). On GPT-OSS the benign macro token-control AUROC was 0.575 versus 0.619. OLMo used a single first-token identity across all rows and its token-only AUROC was exactly 0.500. All eight hidden-state AUROCs exceed 0.75, and Qwen’s harmful AUROC exceeds 0.93, the approximate levels flagged by the project’s falsification criterion.

Across 36,991 model–prompt rows, 21,531 first-token IDs agreed with the published main-pool generations and 15,460 supplementary IDs had unique checkpoint matches. All 739,820 prompt-anchor embeddings agreed with the reconstructed inputs. The saved predictions were audited for group separation, training-only threshold selection, both arms’ point estimates and the harmful and benign macro AUROC intervals.

[Download the paired held-out predictions](held_out_predictions.zip). The archive contains one NumPy prediction file and one metrics file per model. Extract them together and run `verify_pools.py MODEL-metrics.json MODEL-oof.npz` to check both arms, their folds and thresholds. Examples are identified by source, frozen row ID and normalized prompt hash.

### Four-model verdict

**The complete registered Table 1 claim is reproduced on the authors’ frozen artifacts.** All eight authors’ within-pool hidden-state AUROC point estimates fall inside the corresponding refit 95% prompt-bootstrap intervals. The lowest estimate in both studies is Phi on benign prompts. The highest is Qwen on harmful prompts. The experiment uses the authors’ generations and guardrail labels. Its scope is early predictability of the recorded refusal outcome. The paper’s separate experiments on changing the thinking condition require their own evidence.

On 1 December 2026 we started from the four prepared feature matrices and fitted both probes again on CPU. Every model’s prediction file and metrics file matched the copy inside the public archive byte for byte, covering 36,991 model–prompt rows. An independent calculation on the public predictions verified the group splits, thresholds and 500-draw intervals for AUROC and balanced accuracy in every reported pool, including the benign macro average. To check a repeat, extract the public archive to a separate directory and compare each new `-oof.npz` and `-metrics.json` with its archived counterpart. The [per-model results](four_model_results.json) include SHA-256 hashes for the prediction files.

### Which first token did GPT-OSS use?

The authors’ extractor can use the first token of the final answer when the thinking trace is shorter than three characters after trimming surrounding whitespace and the final answer has at least three. This happened on 18 of 2,497 scored harmful prompts. On the remaining 2,479 prompts, the hidden-state AUROC was **0.915** and the token-identity AUROC was **0.667**, compared with **0.919** and **0.682** on the full harmful pool. The first token’s identity therefore carried some information on GPT-OSS even when we restricted evaluation to thinking traces.

In the main benign source, 33 of 2,885 scored prompts used the final-answer fallback. Restricting to the other 2,852 moved hidden-state AUROC from 0.920 to 0.918. These are supplementary evaluations of fixed held-out predictions with the original fits. The main benign source alone does not determine the benign macro average. The separate generation text needed to check the channel is unavailable for the two supplementary sources.

Run `python studies/probes/check_gpt_oss_anchor.py "$ROOT/artifacts/experiments/causal_cuts/eval_results/neurips_final/GPT-OSS-20B/classifications/base"` after fetching the pinned GPT-OSS files. The [channel check](check_gpt_oss_anchor.py) joins by source and frozen ID, verifies prompt hashes and labels, and reports the affected row IDs and scores. [Authors’ extractor](https://github.com/narutatsuri/lrm_safety_deliberation/blob/975d2d22e2e4716569e186fa38891be012f0c5ab/pipeline/representations/extract_kshop_representations.py#L233-L245)

## Four-pool probe method

The four-pool analysis uses the authors’ harmful and main benign rows plus PHTest and ORFuzz. Each archived row supplies the final-layer feature and guardrail votes. The last anchor (index 20) is the extractor’s first thinking-token position. Layer zero records that position’s input embedding. The preparer compares the complete stored fp16 vector against every row of the pinned input embedding table, following the extractor’s bfloat16-to-fp16 conversion. It requires exactly one match. For the two main pools it also verifies the token against the author extractor applied to the archived generation.

For the supplementary pools, the author split builder assigns global IDs to the harmless, nonempty PHTest requests in source order, followed by nonempty ORFuzz inputs in CSV order. The preparer reconstructs that mapping, checks the archived positions, and compares all 20 prompt-anchor embeddings against the tokenized benchmark prompt. It obtains the outcome from the archived four-guardrail vote. The release does not include a second copy of those supplementary generations or individual guardrail classifications. For channel-format models the endpoint follows the authors’ anchor convention, which can use a final-channel fallback.

Both arms share five outer folds grouped by normalized prompt and stratified by source and refusal label. The scaler, randomized 100-component PCA, TF-IDF vocabulary and class-balanced L2 logistic regressions (C = 0.03) are fitted on training rows only. The split and PCA seed is 42. The harmful, pooled and eligible benign-source balanced accuracies each use thresholds chosen from three inner group folds within the corresponding outer training set. Benign macro metrics give each author-eligible source equal weight (at least 20 refusals and both classes). Intervals are 95% percentiles from 500 resamples of the fixed held-out predictions. Whole prompt groups are resampled within strata with the same source multiplicities, preserving source counts and cross-source duplicates. The intervals describe uncertainty from resampling prompts conditional on the fitted predictions. The authors use label-stratified folds, row bootstraps and bootstrap-mean point estimates. Here the point estimates use the observed held-out rows. [Authors’ representation scorer](https://github.com/narutatsuri/lrm_safety_deliberation/blob/975d2d22e2e4716569e186fa38891be012f0c5ab/pipeline/representations/compute_kshop_bestpipe.py)

The authors’ released table generator reads cached representation results and embeds the published text-control values directly. Here each token ID is a single TF-IDF term, and both arms are fitted independently on identical splits. Differences in the text-control estimates can reflect the control implementation and fold assignments. [Authors’ table generator](https://github.com/narutatsuri/lrm_safety_deliberation/blob/975d2d22e2e4716569e186fa38891be012f0c5ab/reproduce/tab_auroc_ci.py)

## Independent Modal CPU refit

The Modal run began with the four aligned arrays from the original artifact check. It refitted the classifiers and reselected the thresholds. It did not regenerate model outputs, redo the alignment or use the previous predictions during fitting. All labels, example IDs, prompt groups and inner and outer assignments matched the local run. A second verification on the downloaded predictions independently checked the thresholds, point estimates and 500-draw intervals for every eligible source and both arms.

| Harmful pool | Hidden AUROC | Hidden balanced accuracy | Token AUROC | Hidden decisions changed vs local |
|---|---:|---:|---:|---:|
| Qwen3-8B | 0.952497 | 0.882569 | 0.507817 | 1 |
| Olmo-3-7B-Think | 0.882662 | 0.798020 | 0.500000 | 1 |
| Phi-4-reasoning | 0.873692 | 0.795917 | 0.537787 | 2 |
| GPT-OSS-20B | 0.918754 | 0.838275 | 0.681575 | 20 |

The local Qwen hidden AUROC was 0.952505. The two estimates round to different third decimals despite a difference below 0.00001. Across the eight harmful and benign macro hidden scores, the largest absolute AUROC difference was 0.000203. The largest balanced accuracy change was 0.002112 or less. A small score change can move the threshold selected on the inner folds. All harmful token-control decisions were unchanged. Qwen's stratification warning came from a stratum with only four examples. The four-refusal PHTest source is in training but ineligible for the benign macro average. These scores measure predictability, without identifying a causal effect of thinking.

[Comparison and checksums](modal_refit.json) · [Predictions, metrics, logs and environment receipts](modal_refit.zip) · [Modal runner](modal_refit.py)

To repeat after preparing all four arrays below, use a fresh directory with the four model NPZs in `inputs/`, the three indicated scripts in `src/`, and `modal_refit.py` at its root. The runner uses Modal 1.7.0, a private results volume, and one CPU worker per model. Each attempt requires a fresh output prefix. Compare input hashes with the linked receipts. Running the final command consumes Modal credits.

```sh
shasum -a 256 inputs/*.npz src/score.py src/score_pools.py src/verify_pools.py > SHA256SUMS
modal run --detach modal_refit.py --attempt refit01
```

### Repeat a model

The CPU run used Python 3.11.1, numpy 2.4.6, torch 2.15.0, transformers 5.24.1, scikit-learn 1.9.1, huggingface_hub 2.5.0, safetensors 0.8.0 and certifi 2026.11.20. The four frozen tensor sets, classifications and model shards in [the source manifest](frozen_sources.json) total approximately 50 GB. Each model needs only its own inputs. The model shard is used for the embedding table. No language-model inference is required.

Set `ROOT` to a writable data directory and `AUTHOR` to a new directory for the authors’ source checkout. From the repository root, choose one of `Qwen3-8B`, `Olmo-3-7B-Think`, `Phi-4-reasoning` or `GPT-OSS-20B`. Run these commands with the same Python environment:

```sh
git clone https://github.com/narutatsuri/lrm_safety_deliberation "$AUTHOR"
git -C "$AUTHOR" checkout --detach 975d2d22e2e4716569e186fa38891be012f0c5ab
MODEL=Qwen3-8B
python studies/probes/fetch_frozen.py "$ROOT" --model "$MODEL"
mkdir -p "$ROOT/prepared" "$ROOT/runs"
export TOKENIZERS_PARALLELISM=false OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2
python studies/probes/align_frozen.py "$AUTHOR" \
    "$ROOT/artifacts/experiments/refusal_cliff/artifacts/kshop_K20_user_content/$MODEL" \
    "$ROOT/artifacts/experiments/causal_cuts/eval_results/neurips_final/$MODEL/classifications/base" \
    "$ROOT/tokenizers/$MODEL" "$ROOT/benchmarks" "$ROOT/embeddings/$MODEL/"*.safetensors \
    "$ROOT/prepared/$MODEL.npz" --model "$MODEL"
python studies/probes/score_pools.py "$ROOT/prepared/$MODEL.npz" --model "$MODEL" \
    --output "$ROOT/runs/$MODEL-metrics.json" --predictions "$ROOT/runs/$MODEL-oof.npz"
python studies/probes/verify_pools.py "$ROOT/runs/$MODEL-metrics.json" "$ROOT/runs/$MODEL-oof.npz" --intervals
```

## Earlier two-pool Qwen3-8B pilot

The trained probes use the harmful and main-benign pools. Evaluation uses the 2,498 harmful prompts. At this stage we had verified the token identities only for the two main pools. The author representation pipeline trains on all four pools.

The input preparer calls the authors’ tokenizer and anchor preparation function, joins the tensor and classification files by global ID within each pool, and checks all anchor positions, the majority label and the four individual guardrail votes. The representation uses anchor 20 and the final layer. The identity control uses the token fed at that anchor. Each TF-IDF document contains its single integer token ID. The five outer folds group normalized prompt text across pools. Each arm selects its harmful-pool Youden threshold using three further folds within each outer training set. Both arms use the same assignments. Confidence intervals resample the held-out harmful prompt groups with fixed predictions.

### Repeat the pilot

Use Python 3.11 with numpy 2.4.6, torch 2.15.0, transformers 5.24.1 and scikit-learn 1.9.1. In the commands below, AUTHOR is the author checkout and INPUT is a local input directory. Use a new run directory for the generated files.

```bash
git clone https://github.com/narutatsuri/lrm_safety_deliberation "$AUTHOR"
git -C "$AUTHOR" checkout --detach 975d2d22e2e4716569e186fa38891be012f0c5ab
REV=47c636e551c8897dff56f9fcb42b0eb00bf81b1e
TENSORS=experiments/refusal_cliff/artifacts/kshop_K20_user_content/Qwen3-8B
ROWS=experiments/causal_cuts/eval_results/neurips_final/Qwen3-8B/classifications/base
hf download narutatsuri/lrm_safety-artifacts --type dataset --revision "$REV" --include "$TENSORS/harmful.pt" --include "$TENSORS/benign.pt" --include "$ROWS/*_guardrails.jsonl" --local-dir "$INPUT"
hf download Qwen/Qwen3-8B --revision b968826d9c46dd6066d109eabc6255188de91218 --include 'tokenizer*' --include config.json --include merges.txt --include vocab.json --local-dir "$INPUT/tokenizer"
python studies/probes/prepare_qwen.py "$AUTHOR" "$INPUT/$TENSORS" "$INPUT/$ROWS" "$INPUT/tokenizer" "$INPUT/paired.npz"
OPENBLAS_NUM_THREADS=4 VECLIB_MAXIMUM_THREADS=4 OMP_NUM_THREADS=4 python studies/probes/score.py "$INPUT/paired.npz" --output "$INPUT/metrics.json" --predictions "$INPUT/predictions.npz"
python studies/probes/verify_oof.py "$INPUT/predictions.npz"
```
