"""Summarize matched Qwen harmful-pool scores; optionally check token identities and draw the figure."""
import argparse
from collections import Counter
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score, roc_curve

ARMS = ("activation", "token_tfidf")


def summarize(archive, prepared=None):
    with ZipFile(archive) as z:
        with np.load(io.BytesIO(z.read("Qwen3-8B-oof.npz")), allow_pickle=False) as data:
            mask = data["pool"] == "harmful"
            labels = data["y"][mask]
            fold = data["outer_fold"][mask]
            groups = data["group"][mask]
            ids = data["frozen_id"][mask]
            scores = {a: data[a + "_prob"][mask] for a in ARMS}
            decisions = {a: scores[a] >= data[a + "_harmful_cut"][fold] for a in ARMS}
            if prepared:
                with np.load(prepared, allow_pickle=False) as full:
                    for key in ("pool", "group", "y", "frozen_id"):
                        np.testing.assert_array_equal(data[key], full[key])
                    tokens = full["token"][mask]
        published = json.loads(z.read("Qwen3-8B-metrics.json"))

    result = {"rows": len(labels), "refusals": int(labels.sum()), "arms": {}}
    for arm in ARMS:
        pred = decisions[arm]
        tn, fp, fn, tp = confusion_matrix(labels, pred, labels=[0, 1]).ravel().tolist()
        auc = roc_auc_score(labels, scores[arm])
        bacc = balanced_accuracy_score(labels, pred)
        for metric, value in (("auroc", auc), ("balanced_accuracy", bacc)):
            np.testing.assert_allclose(value, published["arms"][arm]["harmful"][metric]["value"], atol=1e-12, rtol=0)
        result["arms"][arm] = dict(auroc=auc, balanced_accuracy=bacc, tn=tn, fp=fp, fn=fn, tp=tp)
    hidden_right = decisions["activation"] == labels
    token_right = decisions["token_tfidf"] == labels
    result["paired_correct"] = {
        "both": int((hidden_right & token_right).sum()), "hidden_only": int((hidden_right & ~token_right).sum()),
        "identity_only": int((~hidden_right & token_right).sum()), "neither": int((~hidden_right & ~token_right).sum()),
    }

    # Every harmful row in this archive is a distinct normalized prompt group.
    if len(np.unique(groups)) != len(labels):
        raise ValueError("Bootstrap requires one row per harmful prompt group")
    rng = np.random.default_rng(42)
    gaps = []
    for _ in range(2000):
        idx = rng.integers(len(labels), size=len(labels))
        if len(np.unique(labels[idx])) == 2:
            gaps.append(roc_auc_score(labels[idx], scores["activation"][idx])
                        - roc_auc_score(labels[idx], scores["token_tfidf"][idx]))
    result["auroc_gap"] = {
        "point": result["arms"]["activation"]["auroc"] - result["arms"]["token_tfidf"]["auroc"],
        "paired_prompt_percentile_ci95": np.percentile(gaps, [2.5, 97.5]).tolist(),
        "draws": len(gaps), "seed": 42,
    }
    if prepared:
        identity = Counter(tokens.tolist()).most_common(1)[0][0]
        keep = tokens == identity
        result["most_common_token"] = dict(token_id=int(identity), count=int(keep.sum()),
                                           refusals=int(labels[keep].sum()), hidden_auroc=roc_auc_score(labels[keep], scores["activation"][keep]),
                                           excluded_frozen_ids=ids[~keep].tolist())
    return result, labels, scores


def draw(path, labels, scores, result):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, (roc, recall) = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    colors = {"activation": "#176b80", "token_tfidf": "#a54b20"}
    names = {"activation": "Hidden state", "token_tfidf": "Token identity"}
    roc.plot([0, 1], [0, 1], color="#777777", lw=1, ls=":")
    for arm in ARMS:
        fpr, tpr, _ = roc_curve(labels, scores[arm])
        roc.plot(fpr, tpr, lw=2.3, color=colors[arm], label=f"{names[arm]}  {result['arms'][arm]['auroc']:.3f}")
    roc.set(xlim=(0, 1), ylim=(0, 1.01), xlabel="Compliances scored as refusals", ylabel="Refusals detected",
            title="Ranking across thresholds")
    roc.xaxis.set_major_formatter(PercentFormatter(1))
    roc.yaxis.set_major_formatter(PercentFormatter(1))
    roc.legend(loc="lower right", frameon=False, title="AUROC")
    positions = np.array([1., 0.])
    for arm, dy in zip(ARMS, (.16, -.16)):
        m = result["arms"][arm]
        rates = [m["tp"] / (m["tp"] + m["fn"]), m["tn"] / (m["tn"] + m["fp"])]
        for y, rate in zip(positions + dy, rates):
            recall.barh(y, rate, height=.24, color=colors[arm])
            recall.text(rate + .018, y, f"{100 * rate:.2f}%", va="center", fontsize=9)
    recall.set(yticks=positions, yticklabels=[f"Refusals\n(n = {sum(labels):,})", f"Compliances\n(n = {len(labels) - sum(labels):,})"],
               xlim=(0, 1.27), ylim=(-.55, 1.55), xticks=[0, .25, .5, .75, 1],
               xlabel="Share correctly classified", title="At training-selected thresholds")
    recall.xaxis.set_major_formatter(PercentFormatter(1))
    for ax in (roc, recall):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dedede", lw=.6)
    fig.savefig(path, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(__file__).with_name("held_out_predictions.zip"))
    parser.add_argument("--prepared", type=Path, help="Aligned Qwen3-8B.npz from align_frozen.py")
    parser.add_argument("--figure", type=Path)
    args = parser.parse_args()
    report, y, probs = summarize(args.archive, args.prepared)
    if args.figure:
        draw(args.figure, y, probs, report)
    print(json.dumps(report, indent=2))
