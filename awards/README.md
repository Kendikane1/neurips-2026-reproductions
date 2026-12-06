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

## Competition preparation

| Paper | Proposed build entry | Modal scope |
|---|---|---|
| Drive vs. Decay | Open Artifact — [paired probe dataset](artifact/) | Full 100-epoch panel, 22 H100 runs across 11 pairs |
| Thinking Tokens | Best Explainer — [After Okay](thinking/) | Four CPU refits of both probes using pre-aligned frozen inputs |

Both packages target [Best Reproduction on Modal](https://huggingface.co/Neurips-2026-MLIntern-Repro). The folders contain candidate static Spaces and a dataset, with no claim of submission or award eligibility yet. Each Space needs its own public Hub link and a reviewed public agent trace. The dataset needs a public Hub record. The participant supplies the personal explainer section and both takeaways before submission. The competition form must identify the agents, build entries and actual Modal scope.
