# Reproduction targets

The claim and task below are transcribed verbatim from the [competition Space](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/papers) on 28 November 2026. The evidence locations come from the linked catalogue records.

## Conditional Optimal Bridge for Riemannian Activation Steering

Selected · [Paper 2607.10517](https://arxiv.org/abs/2607.10517v2) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2607.10517.json) · [Author code](https://github.com/arshandalili/cobras/tree/dc8bc11559a65e66ae99099152061cfbd47b10b0)

**Claim**

On LLaMA3.1-8B (base), TruthfulQA True×Info is 68.1 ± 1.3% with ungated COBRAS steering, above every baseline steering method run under the same protocol. The best baseline is SphericalSteer at 63.5 ± 0.9%, followed by ODESteer at 62.5 ± 2.6% and CAA at 61.0 ± 2.0%. The unsteered model scores 43.0 ± 1.5%.

**Task**

Repeat ungated TruthfulQA steering with fixed judges and report truth, information and product separately.

**Evidence**

Table 1, page 8

## Decomposing how prompting steers behavior

RSQ reserve · [Paper 2606.03093](https://arxiv.org/abs/2606.03093v1) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2606.03093.json)

**Claim**

In Figure 3, mean translation explains most prompt-induced hidden-state change for the selected Llama/Qwen text and vision-language models. More expressive maps add smaller, layer-dependent increments; exact plotted values are approximate and pooled over prompt pairs.

**Task**

Reproduce held-out incremental R² profiles for one declared Llama/Qwen model and the paper prompt pairs, then expand to the image models. Keep translation dominance separate from behavioral recovery and report prompt-pair SD bands.

**Evidence**

Figure 3 (middle and bottom rows), page 6; per-dataset breakdowns in Figures 32-37 (Appendix G)

## Do Thinking Tokens Help with Safety?

Selected · [Paper 2606.25013](https://arxiv.org/abs/2606.25013v1) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2606.25013.json) · [Author code](https://github.com/narutatsuri/lrm_safety_deliberation/tree/975d2d22e2e4716569e186fa38891be012f0c5ab)

**Claim**

On Qwen3-8B, a linear probe on the first thinking token's final-layer hidden state predicts the final refusal/compliance outcome on harmful prompts with AUROC 0.948 ± 0.010 (balanced accuracy 0.878 ± 0.019), versus 0.492 ± 0.042 for a TF-IDF probe on the first token's identity; across all four models the within-pool representation AUROC is 0.840-0.948.

**Task**

Recompute first-token refusal probes and token-identity control using frozen artifacts and leakage-free folds.

**Evidence**

Table 1, page 4

## Finding Interpretable Prompt-Specific Circuits in Language Models

Selected · [Paper 2602.13483](https://arxiv.org/abs/2602.13483v2) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2602.13483.json)

**Claim**

Under the same tracing setup, ACC++ circuits for IOI in GPT-2 Small have 85 ± 1 nodes and 154 ± 3 edges versus 205 ± 2 nodes and 639 ± 9 edges for ACC, and across all 8 task/model settings ACC++ circuits are smaller (about 1.8x to 15x fewer nodes and 2x to over 100x fewer edges; the paper summarizes this as 2x to 10x smaller), while keeping precision/recall against reference circuits comparable to ACC.

**Task**

Start with GPT-2 Small IOI as an explicitly partial profile. The full Table 1 claim requires all eight matched task/model settings, graph sizes and reference-circuit precision/recall under the paper’s tracing thresholds.

**Evidence**

Table 1, page 5 (supporting: Figures 18, 19, 23 in Appendix E, pages 27-28)

## Drive vs. Decay: On the Training Dynamics of Joint-Embedding Predictive Architectures

Selected · [Paper 2610.02344](https://arxiv.org/abs/2610.02344v1) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2610.02344.json) · [Author code](https://github.com/jose-melo/drive-vs-decay/tree/3176215b2d1613fd56d7b7eb99f8126aad9bc9cb)

**Claim**

After 100 epochs of I-JEPA, ResidualPred improves frozen-encoder linear-probe accuracy from 64.55 ± 1.71 to 68.61 ± 0.59 on CIFAR-10, 36.83 ± 1.49 to 40.85 ± 0.66 on CIFAR-100, and 71.25 ± 1.14 to 75.31 ± 0.78 on STL-10.

**Task**

Train standard and ResidualPred variants with identical encoders, masking and schedules; evaluate the final-epoch frozen encoder with the specified linear probe. A CIFAR-10-only run establishes only that dataset’s endpoint; reproduce all three for the complete claim.

**Evidence**

Table 4 (image columns), page 9; per-seed values in Tables 19 and 20 (Appendix I.4), pages 46-47

## RSQ: Learning from Important Tokens Leads to Better Quantized LLMs

Selected · [Paper 2503.01820](https://arxiv.org/abs/2503.01820v1) · [Catalogue record](https://huggingface.co/datasets/Neurips-2026-MLIntern-Repro/papers/resolve/8187c351d8201824c2e606d9fb8e299b4709a98c/site/p/2503.01820.json) · [Author code](https://github.com/ylsung/rsq/tree/1a7cf31d09ff69ac2c3c4c5e9da48d70aabd7996)

**Claim**

Quantizing LLaMA3-8B-Instruct to 3-bit with 256×4096-token WikiText-2 calibration, RSQ reaches WikiText-2 perplexity 9.046 ± 0.01 and 10-task average accuracy 65.4 ± 0.1%, versus 9.517 ± 0.11 and 63.8 ± 0.5% for QuaRot under the same setup.

**Task**

Quantize identical model snapshots with RSQ and QuaRot across three seeds, then evaluate WikiText perplexity and all ten accuracy tasks.

**Evidence**

Table 2, page 6
