"""Independently check saved folds and group-bootstrap the harmful-pool metrics."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score


def verify(path):
    with np.load(path) as data:
        folds, groups = data["outer_fold"], data["group"]
        if set(folds) != set(range(5)):
            raise ValueError("Expected five outer folds")
        for fold in range(5):
            if set(groups[folds == fold]) & set(groups[folds != fold]):
                raise ValueError(f"Prompt group crossed outer fold {fold}")
        harmful = data["pool"] == "harmful"
        labels = data["y"][harmful]
        unique, group_index = np.unique(groups[harmful], return_inverse=True)
        rng = np.random.default_rng(42)
        arms = {}
        for arm in ("activation", "token"):
            score = data[f"{arm}_prob"]
            predicted = (score >= data[f"{arm}_outer_thresholds"][folds]).astype(int)
            if not np.array_equal(predicted, data[f"{arm}_pred"]):
                raise ValueError(f"Inconsistent saved predictions for {arm}")
            arms[arm] = score[harmful], predicted[harmful]
        samples = {name: [] for name in arms}
        for _ in range(1000):
            # The same resampled prompts contribute to both arms.
            weights = np.bincount(rng.integers(len(unique), size=len(unique)),
                                  minlength=len(unique))[group_index]
            if len(np.unique(labels[weights > 0])) < 2:
                continue
            for name, (score, prediction) in arms.items():
                samples[name].append([roc_auc_score(labels, score, sample_weight=weights),
                                      balanced_accuracy_score(labels, prediction, sample_weight=weights)])
        return {"interval": "95% percentile bootstrap of fixed OOF predictions by harmful prompt",
                "seed": 42, "draws": len(samples["activation"]), "unique_groups": len(unique),
                "metrics": ["AUROC", "balanced_accuracy"],
                "arms": {name: {"point": [roc_auc_score(labels, score),
                                           balanced_accuracy_score(labels, prediction)],
                                "lower": np.percentile(samples[name], 2.5, axis=0).tolist(),
                                "upper": np.percentile(samples[name], 97.5, axis=0).tolist()}
                         for name, (score, prediction) in arms.items()}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    print(json.dumps(verify(parser.parse_args().predictions), indent=2))
