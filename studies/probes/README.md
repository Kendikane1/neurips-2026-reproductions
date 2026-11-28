# Qwen3-8B paired partial reproduction

The trained probes use the harmful and main-benign pools. Evaluation uses the 2,498 harmful prompts. We could locate frozen supplementary representations but could not verify matching first-token identities for the two supplementary pools. The author representation pipeline trains on all four pools.

The input preparer calls the authors’ tokenizer and anchor preparation function, joins the tensor and classification files by global ID within each pool, and checks all anchor positions, the majority label and the four individual guardrail votes. The representation uses anchor 20 and the final layer. The identity control uses the token fed at that anchor. Each TF-IDF document contains its single integer token ID. The five outer folds group normalized prompt text across pools. Each arm selects its harmful-pool Youden threshold using three further folds within each outer training set. Both arms use the same assignments. Confidence intervals resample the held-out harmful prompt groups with fixed predictions.

## Repeat the run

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
