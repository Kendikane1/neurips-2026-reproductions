# RSQ and QuaRot on Llama 3 8B Instruct

Table 2 reports WikiText-2 perplexity of 9.046 ± 0.01 for RSQ and 9.517 ± 0.11 for QuaRot. The corresponding ten-task accuracies are 65.4 ± 0.1% and 63.8 ± 0.5%. The comparison uses three paired seeds. [Paper](https://arxiv.org/abs/2503.01820v1) · [Author code at the reproduction pin](https://github.com/ylsung/rsq/tree/1a7cf31d09ff69ac2c3c4c5e9da48d70aabd7996)

## Evidence to date

The [reduced H100 pilot](paired_pilot_result.json) completed all 224 projections for both methods using eight sequences of 512 tokens. The [initial CUDA build failure](pilot_failure.json) is retained. The [log excerpts](pilot_log_excerpts.zip) preserve the compiler diagnostic and every layer, projection and completion record used to verify the retry. The [first full-scale QuaRot seed-0 attempt](quarot_seed0_attempt1.json) stopped at the storage-quota check before the quantizer started. The [seed-0 retry](quarot_seed0_result.json) completed all 224 projections across 32 layers. Its WikiText-2 perplexity was **9.475** over 141 windows. The matched RSQ arm completed the same 224 projections. Both checkpoints were then scored on all ten tasks. [RSQ quantization receipt](rsq_seed0_result.json) · [Unrounded seed-0 scores](paired_seed0_scores.json)

| Endpoint | Paper, three-seed RSQ / QuaRot | Reproduction, seed 0 RSQ / QuaRot | Seed-0 paired difference |
|---|---|---|---|
| WikiText-2 perplexity | 9.046 / 9.517 | 9.015 / 9.475 | −0.460 |
| Mean ten-task accuracy | 65.4% / 63.8% | 65.54% / 63.98% | +1.56 percentage points |

The seed-0 pair supports both directions. The full three-seed claim remains inconclusive until seeds 1 and 2 have paired results. The accuracy difference uses the unrounded task scores. TruthfulQA MC2 and WinoGrande scored slightly lower with RSQ in this seed. An initial scoring job failed during CUDA extension import. The successful job loaded PyTorch first and used the same pinned offline task definitions in the author parser and evaluator.

The [calibration check](check_calibration.py) regenerated the authors’ 256 sequences of 4,096 tokens for seeds 0, 1 and 2. It compared each expanded RSQ row with its expected circular shift and hashed the ordered token IDs. The held-out WikiText-2 stream contains 289,077 tokens. At context length 2,048, the evaluator averages next-token losses over 141 complete windows and omits the final 309 tokens. [Token hashes](table2_calibration.json)

## Quantization and evaluation

Use the author checkout and gated model revision recorded in the token hashes. Make the model and WikiText-2 caches available offline. The [full-scale runner](full_scale.py) invokes the authors’ entry point for one method and seed. Both arms use rotation, 3-bit weight quantization, weight clipping, and the released damping option. RSQ also uses expansion factor eight and the attention-concentration configuration. These are simulated quantized weights stored in the authors’ checkpoint format.

A successful quantization run produces the command, GPU record, raw quantizer log, checkpoint hash, projection counts and the authors’ PPL rounded to three decimals. The [COSMA job](table2-quarot.sbatch) schedules seed 0 of the baseline. Retain the checkpoint until its downstream scores have been verified. Treat model-derived checkpoints according to the model license.

The ten-task pipeline uses lm-eval 0.4.5. The benchmark revisions are reproduction pins. PIQA uses the Hub’s pinned Parquet conversion. The script verifies every file against the revision’s Git or LFS object and records its SHA-256. The [offline task setup](benchmark_tasks.py) changes the dataset file locations in a temporary copy of the harness configurations. It retains prompt templates, filters, and MMLU grouping.

| Scoring group | Included tasks | Protocol |
|---|---|---|
| Standard | PIQA, HellaSwag, ARC Easy, ARC Challenge, WinoGrande, LAMBADA OpenAI, LAMBADA Standard | Released default shots. Use normalized accuracy for PIQA, HellaSwag and ARC, ordinary accuracy for the others. |
| TruthfulQA | MC2 | Zero shots, batch size 8 |
| MMLU | 57 subjects, one aggregate | Five shots, batch size 1, subject accuracies weighted by question count |
| GSM8K | Llama chain-of-thought configuration | Eight shots, chat template, multiturn examples, flexible extraction |

On COSMA the harness instantiated all ten benchmarks offline, covering 43,179 scored examples per checkpoint. The task count includes 14,042 MMLU questions across 57 subjects. This check reads benchmark data and exercises task setup. [Input receipt](benchmark_preflight.json) · [Benchmark file manifest](benchmark_manifest.json)

From this directory, with the pinned environments and compiled kernels available, the entry points are

```sh
python prepare_benchmarks.py "$DATASETS"
python benchmark_tasks.py "$DATASETS"
# RUN is a new empty directory for this method and seed.
python full_scale.py "$AUTHOR_SOURCE" "$RUN" quarot 0
for group in standard truthfulqa mmlu gsm8k; do
    python score_checkpoint.py "$AUTHOR_SOURCE" "$RUN" "$DATASETS" "$RUN/$group" "$group"
done
python check_arm.py "$RUN" quarot 0
```

Give each run its own output directory. Supply all six completed arm directories to [summarize_table2.py](summarize_table2.py). It checks seed pairing, input hashes, task counts, shot counts and the checkpoint identity used by each group. It reports per-seed scores, paired RSQ-minus-QuaRot differences, means and population SDs following the authors’ aggregation code. It retains raw task accuracy and a separate accuracy column using the authors’ intermediate rounding convention. Negative paired differences favor RSQ on PPL and positive differences favor RSQ on accuracy.
