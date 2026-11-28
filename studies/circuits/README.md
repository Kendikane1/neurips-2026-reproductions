# Prompt-specific circuits

## Table 1 results for all eight settings

ACC++ produced smaller graphs in every setting. Both methods retained the same prompt IDs in every row. Values are means and sample standard errors across the retained prompts. ACC uses the authors’ archived traces and ACC++ uses fresh traces. [Per-setting results, prompt records and file digests](table1_progress.json) · [All 1,093 fresh ACC++ graphs, 3.5 MB](accpp_prompt_graphs.tar.gz)

| Model/task | Matched/candidates | ACC nodes | ACC++ nodes | ACC edges | ACC++ edges |
| --- | ---: | ---: | ---: | ---: | ---: |
| gemma-2-2b/ioi | 206/256 | 687.80 ± 11.83 | 86.73 ± 3.13 | 7086.34 ± 200.18 | 215.52 ± 11.45 |
| gpt2-small/ioi | 230/256 | 204.56 ± 1.87 | 85.00 ± 1.37 | 639.45 ± 9.10 | 153.73 ± 3.17 |
| pythia-160m/ioi | 159/256 | 123.41 ± 1.79 | 75.80 ± 1.32 | 354.03 ± 7.68 | 146.97 ± 3.81 |
| gemma-2-2b/gp | 94/100 | 120.77 ± 20.41 | 7.59 ± 0.42 | 805.54 ± 158.53 | 7.23 ± 0.54 |
| gpt2-small/gp | 100/100 | 113.92 ± 3.10 | 27.04 ± 0.94 | 262.87 ± 9.69 | 27.87 ± 1.04 |
| pythia-160m/gp | 99/100 | 63.00 ± 2.90 | 33.12 ± 2.01 | 132.14 ± 8.08 | 51.87 ± 4.05 |
| gpt2-small/gt | 166/256 | 175.70 ± 3.02 | 45.16 ± 0.79 | 594.08 ± 11.89 | 81.19 ± 1.90 |
| pythia-160m/gt | 39/256 | 78.05 ± 4.43 | 42.72 ± 4.72 | 176.72 ± 12.94 | 88.08 ± 12.20 |

All 32 archived ACC statistics and 31 of the 32 fresh ACC++ statistics agree with Table 1 at its printed precision. The fresh Gemma IOI edge mean was 215.5194, which rounds to 216. Table 1 prints 215. The corresponding sample standard error was 11.4507. The ratio of ACC mean size to ACC++ mean size ranges from 1.63 to 15.92 for nodes and from 2.01 to 111.35 for edges. Pythia IOI sets the lower node ratio. Pythia GT sets the lower edge ratio and retains 39 of 256 candidates, so that estimate describes a small subset of the prompt pool.

## Reference-circuit precision and recall

Figure 23 supplies a canonical reference for four of the eight size settings. Each percentage below compares **one pooled circuit** with its published reference. Precision is the fraction of retrieved components present in that reference. Recall is the fraction of the reference recovered. The paper uses a 0.1 absolute mean logit-margin cutoff for ACC++ and 0.2 for ACC.

| Model and task | Matched prompts | ACC++ precision | ACC++ recall | ACC precision | ACC recall |
| --- | ---: | ---: | ---: | ---: | ---: |
| GPT-2 Small, indirect object identification | 230 | 19/34 (55.88%) | 19/26 (73.08%) | 19/33 (57.58%) | 19/26 (73.08%) |
| GPT-2 Small, gendered pronouns | 100 | 12/30 (40.00%) | 12/16 (75.00%) | 12/29 (41.38%) | 12/16 (75.00%) |
| GPT-2 Small, greater-than | 166 | 12/32 (37.50%) | 12/12 (100%) | 12/30 (40.00%) | 12/12 (100%) |
| Pythia-160M, indirect object identification | 159 | 10/37 (27.03%) | 10/14 (71.43%) | 11/36 (30.56%) | 11/14 (78.57%) |

At the released cutoffs, ACC++ precision is 1.38–3.53 percentage points lower across the four settings. Recall matches on all three GPT-2 tasks and falls 7.14 points on Pythia IOI, where one reference head accounts for the gap. All 24 precision, recall and F1 results for the two methods agree with the corresponding plotted bars within 0.01 percentage points. The published bars are approximate readings from the vector figure. The exact scores above come from component counts. [Scores at both cutoffs](figure23_progress.json) · [Published bar coordinates and calibration](figure23_published_bars.json) · [Paper, Figure 23](https://arxiv.org/html/2602.13483v2#A5.F23)

The evidence supports smaller ACC++ graphs in every tested setting and reproduces the reported quality comparison where canonical references exist. Comparable recovery depends on the operating point. For example, at a common cutoff of 0.1 on GPT-2 IOI, ACC retrieves 22 of 26 reference heads and ACC++ retrieves 19. At 0.2, those counts are 19 and 15. The four pooled comparisons provide no formal equivalence test or per-prompt uncertainty interval. The other four size settings have no canonical comparison in the authors’ release. [GPT-2 IOI component sets](gpt2_ioi_reference.json) · [GPT-2 GP](gpt2_gp_reference.json) · [GPT-2 GT](gpt2_gt_reference.json) · [Pythia IOI](pythia_ioi_reference.json)

We checked 54,812 ACC++ edge–prompt measurements across the four settings. For each setting we repeated the authors’ full-model intervention on every appearance of the edge closest to the 0.1 cutoff. All four inclusion decisions survived that check. On Pythia IOI the edge appeared on 111 prompts. Its signed mean was −0.098774 in batches of eight and −0.098720 in batches of four. Individual prompt effects differed by as much as 0.00250. This check establishes stability of the nearest edge’s decision for these two batch sizes. [GPT-2 IOI boundary](gpt2_ioi_boundary.json) · [GPT-2 GP boundary](gpt2_gp_boundary.json) · [GPT-2 GT boundary](gpt2_gt_boundary.json) · [Pythia IOI boundary](pythia_ioi_boundary.json)

The evidence package preserves 54 execution logs from successful and failed attempts, including the first Gemma job’s model-loading failure. The retry staged verified weights on node-local storage and completed both Gemma settings. Combined elapsed H100 time was 1 h 00 m 24 s. The archive manifest gives raw and path-redacted digests. [Execution logs and manifest](circuit_run_logs.tar.gz)

## Initial eight-prompt GPT-2 Small IOI pilot

We ran ACC++ on the first eight candidates of the paper’s 256-prompt sequence. All eight had a graph in both arms. On these same prompts, ACC averaged 199.50 ± 5.03 nodes and 632.50 ± 34.71 edges. ACC++ averaged 79.38 ± 3.69 nodes and 150.38 ± 10.38 edges. Both counts fell on every prompt. The ± values are sample standard errors across this short, consecutive batch. [Paired counts and hashes](gpt2_ioi_pilot.json) · [Execution logs, including failed runs](pilot_run_log.txt)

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

### Full GPT-2 Small IOI graph-size result

Both methods produced a graph for the same 230 of 256 seed-zero candidate prompts. Across those 230 pairs, ACC++ had **85.00 ± 1.37 nodes and 153.73 ± 3.17 edges**. The archived ACC graphs had **204.56 ± 1.87 nodes and 639.45 ± 9.10 edges**. Uncertainty is the sample standard error across prompts. All four estimates round to the published Table 1 entries. The eight pilot graph files also matched the corresponding full-run SHA-256 digests. [Per-prompt counts and digests](gpt2_ioi_profile.json)

### GPT-2 Small IOI reference-circuit check

We pooled the 230 matched prompt graphs and compared the resulting circuit with the 26-head Path Patching reference. ACC++ recovered 19 reference heads among 34 retrieved heads. The original ACC solver recovered 19 among 33. Seventeen reference heads were shared. ACC++ alone recovered heads L5H8 and L5H9, and ACC alone recovered L2H2 and L6H9. These values agree with the plotted GPT-2 IOI bars in Figure 23. They describe one pooled circuit per method, so the 230 prompts do not provide 230 independent precision or recall estimates. [Counts, component identities and checks](gpt2_ioi_reference.json) · [Paper, Figure 23](https://arxiv.org/html/2602.13483v2#A5.F23)

| Method | Absolute mean logit-margin cutoff | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| ACC++ at the authors’ cutoff | 0.1 | 19/34 (55.88%) | 19/26 (73.08%) | 63.33% |
| ACC at the authors’ cutoff | 0.2 | 19/33 (57.58%) | 19/26 (73.08%) | 64.41% |
| ACC at the common cutoff of 0.1 | 0.1 | 22/49 (44.90%) | 22/26 (84.62%) | 58.67% |
| ACC++ at the common cutoff of 0.2 | 0.2 | 15/24 (62.50%) | 15/26 (57.69%) | 60.00% |

After the released 0.01 frequency filter, 307 non-root typed edges met the 30-prompt minimum. We evaluated all 25,893 eligible edge–prompt pairs. Each ablation used the prompt’s own singular-vector indices. We averaged signed changes in IO-minus-subject logit margin over that edge’s appearances, applied the absolute-value cutoff, retained root edges, and kept the root's weakly connected component. The released pruning program and independent implementation agreed on the retained nodes and keyed edges. The seven source/direction categories tested against the upstream forward pass had a largest observed absolute discrepancy of 0.000011. The nearest edge mean was 0.000085 from the 0.1 cutoff. We then reran the full author intervention for all 78 appearances of that nearest edge. Its signed mean was −0.10008580, confirming retention. [Boundary check](gpt2_ioi_boundary.json) [Eligible-edge graph with individual intervention effects](gpt2_ioi_interventions.graphml.gz) · [Intervention implementation](intervention_effects.py) · [Independent reference scorer](score_reference.py)

To repeat the check, run the authors’ graph unification from a run directory containing the full prompt GraphML files under `data/traced_graphs/gpt2-small/ioi`. Use the revisions, environment and offline checkpoint described above. Place the paper’s `experiments` and the standalone tracer’s `src` on `PYTHONPATH`. With `STUDY` set to this study directory, run these commands from the run directory.

```sh
python "$ACCPP/experiments/unify_graphs.py" -m gpt2-small -t ioi -n 256 --thresholds 0.01
python "$STUDY/intervention_effects.py" gpt2-small ioi
python "$ACCPP/experiments/prune_intervention_graphs.py" -m gpt2-small -t ioi -n 256
python "$STUDY/score_reference.py" gpt2-small ioi "$ACC" --run "$PWD"
```

### Cross-setting reproduction procedure

We use the seed-zero archived ACC graphs and a fresh ACC++ trace for each setting. Gendered Pronouns has 100 candidate prompts. Indirect Object Identification and Greater-Than each have 256. The tracing entry point applies each task’s original model-correctness filter. We retain all candidates in the evidence file, with a missing graph recorded separately for each method. A setting with different retained IDs requires explicit reporting of the intersection and the unmatched IDs.

For each completed setting, the audit regenerates both datasets, compares the text, tokens, grammatical-role positions and scoring targets at every candidate index, then checks each saved graph against the trace log. It counts directed multigraph nodes and edges with NetworkX and a separate XML parser. Reported means and sample standard errors use the matched prompt indices. The archive supplies the original ACC solver outputs. The generator comparison checks prompt identity under the pinned reconstruction environment. [Cross-setting audit](profile_setting.py) · [Verified settings and per-prompt evidence](table1_progress.json)

The GPT-2 and Pythia runs use the local CPU. Gemma uses float32 on an H100, followed by a CPU audit of inputs and exported graphs. Model snapshots are pinned to GPT-2 `607a30d783dfa663caf39e06633721c8d4cfcd7e`, Pythia-160M `50f5173d932e8e61f858120bcb800b97af589f46` and base Gemma-2-2B `c5ebcd40d208330abc697524c919956e692655cf`. Use the corresponding offline Hub cache and the authors’ standard model aliases. Gemma requires approved access to its base checkpoint.

With the source checkouts and environment described above, set `MODEL` to `gpt2-small`, `EleutherAI/pythia-160m` or `gemma-2-2b`, and `TASK` to `ioi`, `gp` or `gt` as applicable. Set `N` to the candidate count, `DEVICE` to `cpu` or `cuda`, and `BATCH` to 8 for the CPU runs or 4 for Gemma. `RUN` is a fresh directory for this setting. The authors omit Gemma Greater-Than from Table 1.

```sh
export PYTHONPATH="$ACCPP/experiments:$LIB/src"
mkdir -p "$RUN"
python "$ACCPP/experiments/trace.py" -m "$MODEL" -t "$TASK" -n "$N" -s 0 -at dynamic \
  -d "$DEVICE" --batch_size "$BATCH" --label_mode roles -o "$RUN/graphs" > "$RUN/trace.log" 2>&1
python "$STUDY/profile_setting.py" "$MODEL" "$TASK" "$ACC" "$RUN"
```

Figure 23 defines canonical reference comparisons for GPT-2 IOI, GP and GT, and for Pythia IOI. The published references are Path Patching for GPT-2 IOI and GT, ACDC for GPT-2 GP, and EAP-IG for Pythia IOI. The released ACC++ cutoff is 0.1 for each setting. The archived ACC script uses 0.2. We score both cutoffs for both methods so readers can inspect how the operating point affects precision and recall. [Authors’ evaluation pipeline](https://github.com/gaabrielfranco/finding-interpretable-circuits/blob/f7d30cc4dab224c2e280fd2972d8d0a1b4a4b559/experiments/run_interventions_pipeline.sh) · [Original ACC comparison](https://github.com/gaabrielfranco/pinpointing-attention-causal-communication/blob/2a33ff5a878d03cec5efa4986f9db706d397091b/circuit_comparison.sh)


### Check the saved evidence without a model download

Run `python3 studies/circuits/verify_artifacts.py` from the repository root with standard Python and assertions enabled. It parses every archived ACC++ graph, checks its digest, and recomputes the paired means and standard errors from the prompt records. For both ACC++ cutoffs it reconstructs the root-connected components directly from the individual edge effects, scores the retrieved components against the saved references, and checks the independent boundary measurements and archived log hashes. The archived ACC component lists and the upstream CSV are checked against each other by the model-independent scorer when the pinned ACC checkout is present. [Portable verifier](verify_artifacts.py) · [Scorer using the authors’ reference definitions](score_reference.py)

### Repeat the reference comparisons

To reuse the 1,093 verified prompt graphs, create an empty run directory and extract `accpp_prompt_graphs.tar.gz` under `data/traced_graphs` in that directory. Its first two directory levels give the model and task. Run the commands below from the run directory with a pinned CPU environment. Use a separate run directory for each setting, since each intervention database belongs to one model and task. Set `TASK` to `ioi`, `gp` or `gt` for GPT-2, or `ioi` for Pythia.

```sh
mkdir -p data/traced_graphs
tar -xzf "$STUDY/accpp_prompt_graphs.tar.gz" -C data/traced_graphs
export PYTHONPATH="$ACCPP/experiments:$LIB/src"
SHORT=${MODEL##*/}
N=256
if [ "$TASK" = gp ]; then N=100; fi
python "$ACCPP/experiments/unify_graphs.py" -m "$SHORT" -t "$TASK" -n "$N" --thresholds 0.01
if [ "$SHORT" = pythia-160m ]; then
    python "$STUDY/author_effects.py" EleutherAI/pythia-160m "$TASK" --batch 8
    python "$STUDY/prune_keyed_graph.py" -m "$SHORT" -t "$TASK" -n "$N"
    python "$STUDY/score_reference.py" "$SHORT" "$TASK" "$ACC" --run "$PWD" --full-forward > reference.json
else
    python "$STUDY/intervention_effects.py" "$MODEL" "$TASK" --batch 16
    python "$STUDY/prune_keyed_graph.py" -m "$SHORT" -t "$TASK" -n "$N"
    python "$STUDY/score_reference.py" "$SHORT" "$TASK" "$ACC" --run "$PWD" > reference.json
fi
python "$STUDY/check_boundary_effect.py" "$MODEL" "$TASK"
```

Use `MODEL=EleutherAI/pythia-160m` for Pythia and `MODEL=gpt2-small` for GPT-2. The pruning wrapper requests a NetworkX multigraph on read. On GPT-2 GP, NetworkX inferred a simple graph because the eligible graph contained no parallel edges, and the original parser then failed when it requested edge keys. The wrapper leaves the authors’ support, effect and connectivity rules intact. [Pruning wrapper](prune_keyed_graph.py)

For Pythia IOI, the accelerated implementation failed its agreement check on an attention-head bias intervention. It gave −0.16354 on prompt 1 against −0.16061 from the authors’ function, beyond the preset tolerance of 0.001. We started a separate run using the authors’ full-model forward intervention for every eligible edge appearance. The saved failed attempt remains part of the run history. [Full-model intervention runner](author_effects.py)
