# Prompt-specific circuits

## Eight-prompt GPT-2 Small IOI pilot

We ran ACC++ on the first eight candidates of the paper’s 256-prompt sequence. All eight had a graph in both arms. On these same prompts, ACC averaged 199.50 ± 5.03 nodes and 632.50 ± 34.71 edges. ACC++ averaged 79.38 ± 3.69 nodes and 150.38 ± 10.38 edges. Both counts fell on every prompt. The ± values are sample standard errors across this short, consecutive batch. The full eight-setting comparison and reference-circuit quality remain open. [Paired counts and hashes](gpt2_ioi_pilot.json) · [Execution logs, including failed runs](pilot_run_log.txt)

## Archived ACC baseline

We recounted every archived ACC GraphML in the eight model/task settings of Table 1. Across 1,093 graphs, all 16 means and all 16 standard errors agree with the printed table at its precision. For GPT-2 Small on indirect object identification (IOI), the 230 graphs have 204.56 ± 1.87 nodes and 639.45 ± 9.10 edges (mean ± sample standard error). Counting the raw XML elements preserves parallel edges and isolated nodes. A separate NetworkX multigraph read confirmed the node and edge counts for each graph. [All eight settings](acc_baseline.json) · [Paper, Table 1](https://arxiv.org/html/2602.13483v2#S2.T1)

To repeat the baseline audit, clone the original ACC repository and run the counter from this repository. It reads the pinned Git objects.

```sh
git clone https://github.com/gaabrielfranco/pinpointing-attention-causal-communication "$ACC"
git -C "$ACC" checkout --detach 2a33ff5a878d03cec5efa4986f9db706d397091b
python studies/circuits/recount_acc.py "$ACC"
```

## Matched GPT-2 Small IOI traces

The paper’s experiment suite generates 256 mixed-template prompts at seed 0 and retains correctly answered prompts with nonempty traces. We verified that the old and new generators give identical text, token IDs and all 14 role-position arrays for every candidate. A graph filename carries the original candidate ID. The alignment checker hashes each ID together with its prompt, token IDs and positions. The graphs shipped with the original ACC code contain grammatical role labels. Their correspondence to the prompt text relies on the pinned generator and the original tracing script’s global indexing. [Original ACC tracing script](https://github.com/gaabrielfranco/pinpointing-attention-causal-communication/blob/2a33ff5a878d03cec5efa4986f9db706d397091b/tracing.py) · [ACC++ experiment script](https://github.com/gaabrielfranco/finding-interpretable-circuits/blob/f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559/experiments/trace.py)

The local CPU run used Python 3.10.20, PyTorch 2.6.0, Transformers 4.52.1, NumPy 1.26.4, SciPy 1.15.3 and NetworkX 3.4.2. We used the paper’s experiment entry point, the IO minus subject logit direction, grammatical role labels and the dynamic attention threshold. The threshold at a zero-based destination position d is min(1, 2.5/(d+1)). The authors’ experiment requirements specify TransformerLens 2.17.0, while their package metadata specifies 2.16.1. We used 2.17.0. The initial import failed with datasets 2.14.4 and pyarrow 25.0.1. With pyarrow 20.0.0 the tracer loaded. On CPU and Apple MPS, the vendored implementation stopped at its attention-score decomposition check on the first prompt. MPS recorded a maximum absolute score error of 6.32 at layer 1, head 9. The authors’ newer library detected a QK matrix reconstruction error of 0.173 at that same head and recomputed its singular value decomposition. We used that pinned version with the paper’s linear seeding interface for the eight-prompt estimate. Its attention-score checks remained enabled. All three prompt generators produced identical inputs. [Authors’ checked SVD implementation](https://github.com/gaabrielfranco/accpp-tracer/blob/385b1f0fa132348b2cb948065cccf2436a978214/src/accpp_tracer/decomposition.py) [Experiment requirements](https://github.com/gaabrielfranco/finding-interpretable-circuits/blob/f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559/requirements.txt)

As a separate check, we reran prompt 0 using the vendored recursive solver and only replaced its QK factorization with the authors’ checked routine. Both versions produced exactly the same 85 nodes and 182 directed edges, including edge types, multiplicities and singular-vector IDs. This comparison covers one prompt. [Single-prompt verification entry point](checked_svd_trace.py)

### Repeat the first batch

Set ACC, ACCPP and LIB to separate absolute source checkout paths and RUN to a new absolute writable run directory. The following commands assume a Python 3.10 environment with the experiment dependencies above, huggingface-hub 0.31.4 and pyarrow 20.0.0 with datasets 2.14.4. The download uses the modern `hf` CLI. TransformerLens resolves its GPT-2 model through the older `gpt2` repository alias, so we point that name at the pinned snapshot in a run-specific offline cache.

```sh
git clone https://github.com/gaabrielfranco/finding-interpretable-circuits "$ACCPP"
git -C "$ACCPP" checkout --detach f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559
git clone https://github.com/gaabrielfranco/accpp-tracer "$LIB"
git -C "$LIB" checkout --detach 385b1f0fa132348b2cb948065cccf2436a978214
export PYTHONPATH="$LIB/src"
REV=607a30d783dfa663caf39e06633721c8d4cfcd7e
hf download openai-community/gpt2 --revision "$REV" --cache-dir "$RUN/hub" \
  --include model.safetensors --include config.json --include tokenizer.json \
  --include tokenizer_config.json --include vocab.json --include merges.txt
SNAP="$RUN/hub/models--openai-community--gpt2/snapshots/$REV"
export HF_HUB_CACHE="$RUN/offline-hub" HF_HUB_OFFLINE=1
mkdir -p "$HF_HUB_CACHE/models--gpt2/refs" "$HF_HUB_CACHE/models--gpt2/snapshots"
ln -s "$SNAP" "$HF_HUB_CACHE/models--gpt2/snapshots/$REV"
printf '%s' "$REV" > "$HF_HUB_CACHE/models--gpt2/refs/main"
python studies/circuits/check_ioi_prompts.py "$ACC" "$ACCPP" "$SNAP" --library "$LIB" > "$RUN/prompts.json"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 VECLIB_MAXIMUM_THREADS=2 TOKENIZERS_PARALLELISM=false
python "$ACCPP/experiments/trace.py" -m gpt2-small -t ioi -n 256 -s 0 -at dynamic -d cpu \
  --batch_size 8 -b 0 --label_mode roles -o "$RUN/graphs" > "$RUN/trace.log" 2>&1
python studies/circuits/profile_ioi.py "$ACC" "$RUN/graphs" "$RUN/prompts.json" "$RUN/trace.log"
```

Omit `-b 0` to trace the entire 256-prompt setting. To repeat the single-prompt factorization check, run `python studies/circuits/checked_svd_trace.py "$ACCPP" "$LIB" -m gpt2-small -t ioi -n 256 -s 0 -at dynamic -d cpu --batch_size 1 -b 0 --label_mode roles -o "$RUN/checked"` in the same offline environment.

The profile reports only graphs present in both arms over the completed candidate range and retains candidate IDs and file hashes. Reference-circuit precision and recall require the separate aggregation and intervention procedure in Appendix E.
