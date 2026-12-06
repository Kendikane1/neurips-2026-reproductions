"""Refit both Table 1 probes with prompt-grouped nested CV and all four source pools."""
import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from score import build_shared_splits, youden_threshold


POOLS = ("harmful", "benign", "phtest", "orfuzz")
SEED = 42


def masks_for(pool, y):
    masks = {"pooled": np.ones(len(y), dtype=bool), "harmful": pool == "harmful"}
    for name in POOLS[1:]:
        m = pool == name
        if y[m].sum() >= 20 and np.unique(y[m]).size == 2:
            masks[name] = m
    if len(masks) == 2:
        raise ValueError("No eligible benign sources")
    return masks


def refit(features, estimator, y, splits, inners, masks):
    probs = np.full(len(y), np.nan)
    calibration_by_fold = np.full((len(splits), len(y)), np.nan)
    thresholds = {name: [] for name in masks}
    for k, ((tr, te), inner) in enumerate(zip(splits, inners)):
        calibration = np.full(len(tr), np.nan)
        for fit, val in inner:
            clf = clone(estimator).fit(features[tr[fit]], y[tr[fit]])
            calibration[val] = clf.predict_proba(features[tr[val]])[:, 1]
        if not np.isfinite(calibration).all():
            raise ValueError("Missing inner predictions")
        calibration_by_fold[k, tr] = calibration
        for name, mask in masks.items():
            inside = mask[tr]
            thresholds[name].append(youden_threshold(y[tr][inside], calibration[inside]))
        clf = clone(estimator).fit(features[tr], y[tr])
        probs[te] = clf.predict_proba(features[te])[:, 1]
    if not np.isfinite(probs).all():
        raise ValueError("Missing held-out predictions")
    return probs, thresholds, calibration_by_fold


def weighted_metric(y, probs, pred, weight):
    neg, pos = (weight[y == k].sum() for k in (0, 1))
    if not neg or not pos:
        return np.array([np.nan, np.nan])
    bacc = (weight[(y == 0) & (pred == 0)].sum()/neg + weight[(y == 1) & (pred == 1)].sum()/pos)/2
    return np.array([roc_auc_score(y, probs, sample_weight=weight), bacc])


def summarize(y, group, pool, masks, fold, probs, thresholds, draws):
    eligible = [name for name in masks if name not in ("pooled", "harmful")]
    decisions = {name: probs >= np.asarray(cuts)[fold] for name, cuts in thresholds.items()}
    unique, inverse = np.unique(group, return_inverse=True)
    # Preserve every source size even for duplicates that span sources. Draw whole
    # prompt groups within strata of equal row multiplicities across the four pools.
    membership = np.stack([np.bincount(inverse[pool == name], minlength=len(unique))
                           for name in POOLS], axis=1)
    _, stratum = np.unique(membership, axis=0, return_inverse=True)
    strata = [np.flatnonzero(stratum == label) for label in np.unique(stratum)]
    rng = np.random.default_rng(SEED)
    trace = {name: [] for name in [*masks, "benign_macro"]}
    # One bootstrap multiplicity per prompt across the entire dataset, shared by both arms.
    for index in range(draws + 1):
        weights = np.ones(len(y), dtype=int)
        if index:
            sampled = np.concatenate([rng.choice(s, size=len(s), replace=True) for s in strata])
            weights = np.bincount(sampled, minlength=len(unique))[inverse]
        for name, m in masks.items():
            trace[name].append(weighted_metric(y[m], probs[m], decisions[name][m], weights[m]))
        trace["benign_macro"].append(np.mean([trace[name][-1] for name in eligible], axis=0))
    report = {}
    for name, vals in trace.items():
        arr = np.asarray(vals)
        valid = arr[1:][np.isfinite(arr[1:]).all(axis=1)]
        if len(valid) == 0:
            raise ValueError(f"No defined bootstrap draws for {name}")
        lo, hi = np.percentile(valid, [2.5, 97.5], axis=0)
        report[name] = {metric: {"value": float(arr[0, col]), "ci95": [float(lo[col]), float(hi[col])]}
                        for col, metric in enumerate(("auroc", "balanced_accuracy"))}
        report[name]["valid_draws"] = len(valid)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input", type=Path)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--predictions", required=True, type=Path)
    args = ap.parse_args()
    with np.load(args.input, allow_pickle=False) as d:
        X, y, tokens, group, pool, ids = [d[k] for k in ("X", "y", "token", "group", "pool", "frozen_id")]
    n = len(y)
    if (X.ndim != 2 or len(X) != n or not np.isfinite(X).all()
            or any(v.shape != (n,) for v in (group, pool, tokens, ids, y))
            or not np.issubdtype(tokens.dtype, np.integer) or not np.issubdtype(X.dtype, np.floating)
            or not np.issubdtype(ids.dtype, np.integer) or not np.issubdtype(y.dtype, np.integer)
            or any(len(h) != 64 or set(h) - set("0123456789abcdef") for h in set(group))
            or set(pool) != set(POOLS) or not np.isin(y, [0, 1]).all()
            or len(set(zip(pool, ids))) != n or np.any(group == "") or np.any(tokens < 0)):
        raise ValueError("Invalid paired archive")
    splits, inners, fold = build_shared_splits(y, group, pool)
    masks = masks_for(pool, y)
    doc = np.array([str(t) for t in tokens])
    logreg = LogisticRegression(C=.03, class_weight="balanced", max_iter=3000, random_state=SEED)
    arms = {
        "activation": (X, make_pipeline(StandardScaler(), PCA(100, svd_solver="randomized", random_state=SEED), clone(logreg))),
        "token_tfidf": (doc, make_pipeline(TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False), clone(logreg))),
    }
    report = dict(model=args.model, n=n, unique_prompt_groups=len(set(group)), seed=SEED,
                  outer_folds=5, inner_folds=3, bootstrap_draws=500, pools={}, arms={},
                  benign_macro_sources=[k for k in masks if k in POOLS[1:]])
    for name in POOLS:
        m = pool == name
        report["pools"][name] = {"n": int(m.sum()), "refusals": int(y[m].sum())}
    inner_fold = np.full((len(splits), n), -1, dtype=np.int8)
    for k, ((tr, _), inner) in enumerate(zip(splits, inners)):
        for j, (_, val) in enumerate(inner):
            inner_fold[k, tr[val]] = j
    pred = dict(y=y, outer_fold=fold, inner_fold=inner_fold, group=group, pool=pool, frozen_id=ids)
    for name, (features, estimator) in arms.items():
        probs, cuts, calibration = refit(features, estimator, y, splits, inners, masks)
        report["arms"][name] = summarize(y, group, pool, masks, fold, probs, cuts, 500)
        pred[name + "_prob"] = probs
        pred[name + "_inner_prob"] = calibration
        for scope, values in cuts.items():
            pred[name + "_" + scope + "_cut"] = values
        print(name, report["arms"][name]["harmful"], flush=True)
    np.savez(args.predictions, **pred)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")


if __name__ == "__main__":
    main()
