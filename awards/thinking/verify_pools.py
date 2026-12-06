"""Verify the folds, train-only thresholds, Table 1 estimates and optional intervals."""
import argparse
from collections import defaultdict
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_intervals(report, data):
    # Expand sampled groups into rows. The scorer instead assigns integer weights
    # to the original rows, so these two paths can check one another.
    y, pool, group = (data[k] for k in ("y", "pool", "group"))
    groups = defaultdict(list)
    for i, key in enumerate(group):
        groups[key].append(i)
    strata = defaultdict(list)
    for _, rows in sorted(groups.items()):
        signature = tuple(sum(pool[i] == source for i in rows)
                          for source in ("harmful", "benign", "phtest", "orfuzz"))
        strata[signature].append(rows)
    bins = [np.asarray(strata[k], dtype=int) for k in sorted(strata)]
    rng = np.random.default_rng(report["seed"])
    scores = {arm: data[arm + "_prob"] for arm in report["arms"]}
    benign = report["benign_macro_sources"]
    fold = data["outer_fold"]
    scopes = ["pooled", "harmful", *benign]
    decisions = {arm: {s: prob >= data[f"{arm}_{s}_cut"][fold] for s in scopes}
                 for arm, prob in scores.items()}
    draws = {arm: {s: [] for s in [*scopes, "benign_macro"]} for arm in scores}
    for _ in range(report["bootstrap_draws"]):
        idx = np.concatenate([rows[rng.choice(len(rows), len(rows), replace=True)].ravel()
                              for rows in bins])
        sources = {"pooled": idx, **{s: idx[pool[idx] == s] for s in ["harmful", *benign]}}
        for arm, prob in scores.items():
            values = {}
            for source, rows in sources.items():
                labels = y[rows]
                if np.unique(labels).size == 2:
                    values[source] = (roc_auc_score(labels, prob[rows]),
                                      balanced_accuracy_score(labels, decisions[arm][source][rows]))
                else:
                    values[source] = (np.nan, np.nan)
                draws[arm][source].append(values[source])
            draws[arm]["benign_macro"].append(np.mean([values[s] for s in benign], axis=0))
    for arm, traces in draws.items():
        for scope, trace in traces.items():
            summary = report["arms"][arm][scope]
            samples = np.asarray(trace)
            valid = samples[np.isfinite(samples).all(axis=1)]
            check(len(valid) == summary["valid_draws"], f"{arm}/{scope}: bootstrap count differs")
            for col, key in enumerate(("auroc", "balanced_accuracy")):
                np.testing.assert_allclose(np.percentile(valid[:, col], [2.5, 97.5]),
                                           summary[key]["ci95"], rtol=0, atol=1e-12,
                                           err_msg=f"{arm}/{scope}/{key}")


def verify(metrics_path, predictions_path, intervals=False):
    report = json.loads(metrics_path.read_text())
    with np.load(predictions_path, allow_pickle=False) as d:
        y, pool, group, fold, inner = [d[k] for k in ("y", "pool", "group", "outer_fold", "inner_fold")]
        check(len(y) == report["n"] and len(set(group)) == report["unique_prompt_groups"], "Counts differ")
        check(set(fold) == set(range(5)) and inner.shape == (5, len(y)), "Invalid fold shape")
        counts = {}
        for source in ("harmful", "benign", "phtest", "orfuzz"):
            m = pool == source
            counts[source] = {"n": int(sum(m)), "refusals": int(y[m].sum())}
        check(counts == report["pools"], "Source counts differ")
        eligible = [s for s in ("benign", "phtest", "orfuzz")
                    if 20 <= counts[s]["refusals"] < counts[s]["n"]]
        check(eligible == report["benign_macro_sources"], "Benign eligibility differs")
        scopes = {"harmful": pool == "harmful", "pooled": np.ones(len(y), bool)}
        scopes.update({s: pool == s for s in eligible})
        for k in range(5):
            test = fold == k
            check(not set(group[test]).intersection(group[~test]), "Outer prompt leakage")
            check(np.all(inner[k, test] == -1) and set(inner[k, ~test]) == {0, 1, 2}, "Invalid inner folds")
            for j in range(3):
                val = inner[k] == j
                check(not set(group[val]).intersection(group[~test & ~val]), "Inner prompt leakage")
        for arm, by_scope in report["arms"].items():
            outer = d[arm + "_prob"]
            cal = d[arm + "_inner_prob"]
            check(np.all((0 <= outer) & (outer <= 1)), "Invalid outer probabilities")
            estimates = {}
            for name, m in scopes.items():
                cut = d[arm + "_" + name + "_cut"]
                for k in range(5):
                    check(np.isnan(cal[k, fold == k]).all(), "Outer test data included in calibration")
                    fit = m & (fold != k)
                    fp, tp, thresholds = roc_curve(y[fit], cal[k, fit])
                    finite = np.isfinite(thresholds)
                    threshold = thresholds[finite][np.argmax((tp - fp)[finite])]
                    check(threshold == cut[k], "Stored threshold differs from inner-only optimum")
                estimates[name] = np.array([roc_auc_score(y[m], outer[m]),
                                            balanced_accuracy_score(y[m], outer[m] >= cut[fold[m]])])
            estimates["benign_macro"] = np.mean([estimates[name] for name in eligible], axis=0)
            for name, values in estimates.items():
                expected = [by_scope[name][key]["value"] for key in ("auroc", "balanced_accuracy")]
                np.testing.assert_allclose(expected, values, rtol=0, atol=1e-12)
        if intervals:
            check_intervals(report, d)
            print("Verified AUROC and balanced accuracy intervals for both arms and every reported pool.")
    print(f"{report['model']}: verified 5 outer and 15 inner group splits, thresholds, and both arms' point estimates.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("metrics", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--intervals", action="store_true", help="Independently resample all reported intervals.")
    args = parser.parse_args()
    verify(args.metrics, args.predictions, args.intervals)
