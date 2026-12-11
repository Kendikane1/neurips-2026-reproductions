# Reproduction packages

Each folder is self-contained. Download the repository, then open the relevant `index.html` locally. The pages read their bundled measurements and need no server, login or GPU. GitHub’s file viewer shows the source.

| Study | What to try | Evidence |
|---|---|---|
| [Drive vs. Decay](jepa/README.md) | Pick a seed, move through training and compare with the fixed epoch-100 result. | [Paired gains](jepa/pairs.csv) · [Training logs](jepa/evidence.zip) · [App logs](jepa/logs.zip) |
| [Thinking Tokens](thinking/README.md) | Predict which of two “Okay” answers ended in refusal, switch probes, then inspect a genuine ranking error. | [Matched predictions](thinking/modal_refit.zip) · [Four-model audit](thinking/audit.log) |

## Check the numbers

From the repository root with Python 3.11, use fresh output directories. These commands run locally. Only the dependency installation needs network access.

```bash
python awards/jepa/reproduce.py audit --out check-jepa
python -m pip install -r awards/thinking/requirements.txt
python awards/thinking/reproduce.py audit --work check-thinking
```

The [dataset card](artifact/README.md) includes a standard-library example for a leave-one-seed-out analysis. The [tracker](../TRACKER.md) records the original study sequence, failed attempts and compute use.

## Public reproduction materials

| Paper | Reproduction Space | Build entry | Compute |
|---|---|---|---|
| Drive vs. Decay | [Eleven matched pairs](https://huggingface.co/spaces/arizakml/neurips26-drive-vs-decay) | [Paired probes and training curves](https://huggingface.co/datasets/arizakml/neurips26-drive-vs-decay-paired-probes) | All 22 final runs on Modal H100s |
| Thinking Tokens | [After Okay](https://huggingface.co/spaces/arizakml/neurips26-thinking-tokens) | Interactive explainer in the reproduction Space | Four frozen-input CPU refits on Modal |
| Prompt-Specific Circuits | [Eight matched settings](https://huggingface.co/spaces/arizakml/neurips26-prompt-specific-circuits) | [Graphs, prompt IDs and reference evidence](https://huggingface.co/datasets/arizakml/neurips26-matched-prompt-circuits) | Local CPU and COSMA H100 |
| COBRAS | [TruthfulQA generation and judging](https://huggingface.co/spaces/arizakml/neurips26-cobras-truthfulqa) | [Paired truth and information labels](https://huggingface.co/datasets/arizakml/neurips26-cobras-judge-labels) | All 81 full-model settings on Modal A100s |
| RSQ | [One complete paired seed](https://huggingface.co/spaces/arizakml/neurips26-rsq-quarot) | [Checkpoint and scoring receipts](https://huggingface.co/datasets/arizakml/neurips26-rsq-paired-scores) | COSMA H100 |

Each Space includes a paper-versus-reproduction comparison, audit instructions, run evidence and a link to reviewed research sessions. The RSQ three-seed claim remains open. The [competition form](https://huggingface.co/spaces/Neurips-2026-MLIntern-Repro/neurips26-submission-form) records entries separately from publication on the Hub. As of 11 December, these five Spaces are public and formal entry receipts are pending.
