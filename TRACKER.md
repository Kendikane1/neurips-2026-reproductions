# Reproduction tracker

Portfolio approved 28 November 2026. The approved substitute for RSQ is **Decomposing how prompting steers behavior** if the RSQ pilot fails. The remaining two screened papers are outside the approved portfolio.

| Paper | arXiv ID | Portfolio | Progress | Latest evidence or submission |
|---|---|---|---|---|
| Do Thinking Tokens Help with Safety? | 2606.25013 | Selected | All four frozen-artifact probe refits verified | [Results and protocol](studies/probes/README.md) · [all metrics](studies/probes/four_model_results.json) |
| Drive vs. Decay | 2610.02344 | Selected | 22 author records checked, training pending | [Per-seed audit](studies/jepa/author_records.json) |
| Finding Interpretable Prompt-Specific Circuits | 2602.13483 | Selected | All eight size settings and all four published reference comparisons verified | [Full results and verification](studies/circuits/README.md) |
| Conditional Optimal Bridge | 2607.10517 | Selected | Joint judge scorer checked on fixture | [Scorer](studies/cobras/score.py) |
| RSQ | 2503.01820 | Selected | Pilot stopped during CUDA compilation, before either arm ran | [Pilot](studies/rsq/pilot.py) |
| Decomposing how prompting steers behavior | 2606.03093 | RSQ reserve | Standby | — |

## Run history

One entry per attempt. The evidence field can point to logs, an artifact manifest, a verified return, or the final public Space. Record GPU or CPU hours with the device and actual Colab CUs separately. A full run and a reduced pilot can have different scientific conclusions.

| Date | Paper ID | Scope / run ID | Environment | Usage | Outcome and evidence |
|---|---|---|---|---|---|
| 2026-11-28 | 2606.25013 | Qwen3-8B, harmful + main benign training | Local CPU | 0 GPU h, 0 CUs | Hidden AUROC 0.9478, token AUROC 0.5020 on 2,498 harmful prompts. [Protocol](studies/probes/README.md) |
| 2026-11-28 | 2610.02344 | Epoch-100 author record audit | Local CPU | 0 GPU h, 0 CUs | Six means and sample SDs agree at reported precision. Independent training pending. [Records](studies/jepa/author_records.json) |
| 2026-11-28 | 2503.01820 | RSQ prerequisites | Local CPU | 0 GPU h, 0 CUs | Reduced paired command generated. Gated snapshot and cluster session needed for execution. Reserve stays on standby. |
| 2026-11-28 | 2503.01820 | RSQ and QuaRot pilot preflight | Local CPU and COSMA login | 0 GPU h, 0 CUs | All four model shard SHA-256 hashes matched the Hub. The pinned author loader produced 8 × 512 calibration tokens and 64 rotated sequences for RSQ. [CPU evidence](studies/rsq/preflight.json). Dedicated project storage created. The daytime H100 test-only request returned “Requested node configuration is not available”. No GPU job submitted at this checkpoint. [Batch script](studies/rsq/cosma-pilot.sbatch) |
| 2026-11-28 | 2503.01820 | RSQ staging checkpoint | COSMA login | 0 GPU h, 0 CUs | Software release checksum matched. PyTorch, Transformers and both offline WikiText splits loaded on COSMA. Model transfer interrupted before remote checksum verification. One exact H100 submission approved and pending. |
| 2026-11-28 | 2503.01820 | RSQ remote input verification | COSMA login | 0 GPU h, 0 CUs | All ten pinned input files passed SHA-256. Opened all four shards, matched all 291 tensor names to the index, and loaded the tokenizer offline. |
| 2026-11-28 | 2503.01820 | Pilot 12457831 | COSMA gn004 H100 requested | 0 GPU h at submission, 0 CUs | Exact submission accepted at 19:00 UK time. Initial state PENDING (Priority). |
| 2026-11-28 | 2606.25013 | First-token probes, four models, four source pools | Local CPU | 0 GPU h, 0 CUs | Refit both arms on prompt-grouped folds. Qwen harmful hidden AUROC 0.953, balanced accuracy 0.883, token AUROC 0.508. Across models, within-pool hidden AUROC 0.845–0.953. [Metrics and alignment checks](studies/probes/four_model_results.json) |
| 2026-11-28 | 2602.13483 | ACC archive audit and GPT-2 Small IOI pilot, first eight of 256 candidates | Local CPU, Apple MPS diagnostic | 0 external GPU h, 0 CUs | All 32 baseline means and SEs agree at printed precision across 1,093 graphs. Mean ACC++/ACC nodes 79.38/199.50 and edges 150.38/632.50 on eight aligned prompts. The original CPU and MPS attempts failed the attention-score check. A checked factorization resolved the failure. [Protocol](studies/circuits/README.md) · [Paired counts and hashes](studies/circuits/gpt2_ioi_pilot.json) |
| 2026-11-28 | 2602.13483 | Full GPT-2 IOI size profile, 256 candidates | Local CPU | 0 external GPU h, 0 CUs | Both methods retained the same 230 prompts. ACC++ averaged 85.00 nodes and 153.73 edges, ACC averaged 204.56 and 639.45. All eight pilot graphs reappeared byte-for-byte. [Matched prompt records](studies/circuits/gpt2_ioi_profile.json) |
| 2026-11-28 | 2602.13483 | GPT-2 IOI Appendix E reference check, 25,893 edge–prompt ablations | Local CPU | 0 external GPU h, 0 CUs | At the released method-specific cutoffs, ACC++ recovered 19 of 26 heads among 34 retrieved. ACC recovered 19 among 33. [Same-cutoff sensitivity and count audit](studies/circuits/gpt2_ioi_reference.json) |
| 2026-11-28 | 2602.13483 | All eight Table 1 rows, 1,093 matched prompts | Local CPU and one COSMA H100 | H100 elapsed 1 h 00 m 24 s across two jobs, 0 CUs | Seven ACC++ rows match all printed statistics. Gemma IOI has 215.52 ± 11.45 edges versus the printed 215 ± 11. Both arms retain identical IDs in all eight rows. The first Gemma attempt ended in a native bus error during loading (1 m 29 s). The retry with verified node-local weights completed both settings (58 m 55 s). [Paired results](studies/circuits/table1_progress.json) |
| 2026-11-28 | 2602.13483 | Four Figure 23 panels, 54,812 fresh edge–prompt measurements | Local CPU | 0 external GPU h, 0 CUs | All four pooled precision/recall/F1 comparisons agree with the plotted values at the authors’ cutoffs. Pythia IOI recovered 10/14 reference heads with ACC++ and 11/14 with archived ACC. An accelerated Pythia attempt failed its numerical check and was replaced by the authors’ full-model intervention. The nearest-edge decisions passed an independent rerun in every setting. [Reference results](studies/circuits/figure23_progress.json) · [Run logs](studies/circuits/circuit_run_logs.tar.gz) |
| 2026-11-28 | 2503.01820 | Pilot 12457831, final outcome | COSMA H100 NVL | 43 GPU seconds, 0 CUs | Both CUDA extension builds failed. The paired pilot produced no accuracy or perplexity measurements. [Failure record](studies/rsq/pilot_failure.json) |
