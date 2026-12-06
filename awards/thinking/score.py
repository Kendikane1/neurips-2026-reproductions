import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

VALID_POOLS = {"harmful", "benign"}
OUTER_FOLDS = 5
INNER_FOLDS = 3
SEED = 42


def load_and_validate(npz_path: Path):
    required = ("X", "y", "token", "group", "pool")
    with np.load(npz_path, allow_pickle=False) as data:
        missing = [k for k in required if k not in data]
        if missing:
            raise ValueError(f"Missing required NPZ arrays: {missing}")
        X = data["X"]
        y = data["y"]
        token = data["token"]
        group = data["group"]
        pool = data["pool"]

    if X.ndim != 2 or X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X must be a non-empty 2D float array.")
    if not np.issubdtype(X.dtype, np.floating):
        raise ValueError(f"X must have floating dtype, got {X.dtype}.")
    X = np.asarray(X, dtype=np.float64)
    if not np.all(np.isfinite(X)):
        raise ValueError("X contains non-finite values.")

    n = X.shape[0]
    for name, arr in (("y", y), ("token", token), ("group", group), ("pool", pool)):
        if arr.ndim != 1 or arr.shape[0] != n:
            raise ValueError(f"{name} must be 1D of length {n}, got shape {arr.shape}.")

    if not (np.issubdtype(y.dtype, np.integer) or y.dtype.kind == "b"):
        raise ValueError(f"y must be integer or boolean 0/1, got {y.dtype}.")
    y = np.asarray(y, dtype=np.int64)
    if not np.all((y == 0) | (y == 1)):
        raise ValueError("y must contain only 0 and 1.")

    if not np.issubdtype(token.dtype, np.integer) or token.dtype.kind == "b":
        raise ValueError(f"token must be an integer array, got {token.dtype}.")
    token = np.asarray(token, dtype=np.int64)
    if np.any(token < 0):
        raise ValueError("token must contain non-negative integer token IDs.")

    if group.dtype.kind != "U":
        raise ValueError(f"group must be a unicode string array, got {group.dtype}.")
    if any(not s.strip() for s in group):
        raise ValueError("group contains empty values.")

    if pool.dtype.kind != "U":
        raise ValueError(f"pool must be a unicode string array, got {pool.dtype}.")
    pool_set = set(pool.tolist())
    invalid_pools = pool_set - VALID_POOLS
    if invalid_pools:
        raise ValueError(f"pool contains invalid values: {sorted(invalid_pools)}")
    if "harmful" not in pool_set:
        raise ValueError("pool must contain at least some 'harmful' rows.")

    harm_y = y[pool == "harmful"]
    if len(np.unique(harm_y)) < 2:
        raise ValueError("harmful pool must contain both classes 0 and 1.")

    return X, y, token, group, pool


def build_shared_splits(y, group, pool, outer_folds=OUTER_FOLDS, inner_folds=INNER_FOLDS, seed=SEED):
    n = len(y)
    if len(np.unique(group)) < outer_folds:
        raise ValueError(f"Need at least {outer_folds} unique groups for outer CV.")

    strat_label = np.asarray([f"{p}:{yi}" for p, yi in zip(pool, y)], dtype="U")
    outer_cv = StratifiedGroupKFold(n_splits=outer_folds, shuffle=True, random_state=seed)
    outer_splits = list(outer_cv.split(np.zeros(n), strat_label, group))

    outer_fold = np.full(n, -1, dtype=np.int64)
    inner_splits_by_fold = []

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        if len(tr_idx) == 0 or len(te_idx) == 0:
            raise ValueError(f"Outer fold {fold_idx} has an empty split.")
        if np.any(outer_fold[te_idx] != -1):
            raise ValueError(f"Duplicate outer fold assignment in fold {fold_idx}.")
        if set(group[tr_idx]).intersection(group[te_idx]):
            raise ValueError(f"Group leakage detected in outer fold {fold_idx}.")
        outer_fold[te_idx] = fold_idx

        tr_groups = group[tr_idx]
        if len(np.unique(tr_groups)) < inner_folds:
            raise ValueError(f"Outer fold {fold_idx} has fewer than {inner_folds} training groups.")

        inner_cv = StratifiedGroupKFold(n_splits=inner_folds, shuffle=True, random_state=seed)
        in_splits = list(inner_cv.split(np.zeros(len(tr_idx)), strat_label[tr_idx], tr_groups))
        assigned = np.zeros(len(tr_idx), dtype=np.int64)
        for in_idx, (in_tr, in_va) in enumerate(in_splits):
            if len(in_tr) == 0 or len(in_va) == 0:
                raise ValueError(f"Empty inner split {in_idx} in outer fold {fold_idx}.")
            if set(tr_groups[in_tr]).intersection(tr_groups[in_va]):
                raise ValueError(f"Group leakage in inner split {in_idx} of outer fold {fold_idx}.")
            assigned[in_va] += 1
        if not np.all(assigned == 1):
            raise ValueError(f"Unassigned or duplicated inner CV rows in outer fold {fold_idx}.")
        inner_splits_by_fold.append(in_splits)

    if np.any(outer_fold < 0):
        raise ValueError("Unassigned rows remain after outer CV splitting.")

    return outer_splits, inner_splits_by_fold, outer_fold


def youden_threshold(y_true, probs):
    if len(np.unique(y_true)) < 2:
        raise ValueError("Harmful inner OOF split requires both classes for Youden cutoff.")
    fpr, tpr, thresholds = roc_curve(y_true, probs)
    finite = np.isfinite(thresholds)
    if not np.any(finite):
        raise ValueError("No finite ROC thresholds available for Youden cutoff.")
    fpr, tpr, thresholds = fpr[finite], tpr[finite], thresholds[finite]
    return float(thresholds[int(np.argmax(tpr - fpr))])


def score_arm(features, y, pool, outer_splits, inner_splits_by_fold, pipeline):
    n = len(y)
    oof_probs = np.full(n, np.nan, dtype=np.float64)
    oof_preds = np.full(n, -1, dtype=np.int64)
    outer_thresholds = np.full(len(outer_splits), np.nan, dtype=np.float64)

    for fold_idx, (tr_idx, te_idx) in enumerate(outer_splits):
        inner_probs = np.full(len(tr_idx), np.nan, dtype=np.float64)
        for in_tr, in_va in inner_splits_by_fold[fold_idx]:
            tr_rows = tr_idx[in_tr]
            va_rows = tr_idx[in_va]
            if len(np.unique(y[tr_rows])) < 2:
                raise ValueError(f"Inner training fold in outer fold {fold_idx} has one class.")
            inner_est = clone(pipeline)
            inner_est.fit(features[tr_rows], y[tr_rows])
            inner_probs[in_va] = inner_est.predict_proba(features[va_rows])[:, 1]

        if not np.all(np.isfinite(inner_probs)):
            raise ValueError(f"Unassigned or non-finite inner OOF probabilities in fold {fold_idx}.")

        harm_tr = pool[tr_idx] == "harmful"
        if not np.any(harm_tr):
            raise ValueError(f"Outer training fold {fold_idx} has no harmful rows.")
        thr = youden_threshold(y[tr_idx][harm_tr], inner_probs[harm_tr])
        outer_thresholds[fold_idx] = thr

        if len(np.unique(y[tr_idx])) < 2:
            raise ValueError(f"Outer training fold {fold_idx} has only one class.")
        outer_est = clone(pipeline)
        outer_est.fit(features[tr_idx], y[tr_idx])
        probs_te = outer_est.predict_proba(features[te_idx])[:, 1]
        oof_probs[te_idx] = probs_te
        oof_preds[te_idx] = (probs_te >= thr).astype(np.int64)

    if not np.all(np.isfinite(oof_probs)) or not np.all(np.isin(oof_preds, [0, 1])):
        raise ValueError("Unassigned or invalid outer OOF predictions.")

    return oof_probs, oof_preds, outer_thresholds


def main():
    parser = argparse.ArgumentParser(description="Paired partial binary probe scorer.")
    parser.add_argument("npz", type=Path, help="Input NPZ with X, y, token, group, pool.")
    parser.add_argument("--output", type=Path, required=True, help="Output JSON summary path.")
    parser.add_argument("--predictions", type=Path, required=True, help="Output NPZ predictions path.")
    args = parser.parse_args()

    X, y, token, group, pool = load_and_validate(args.npz)
    outer_splits, inner_splits_by_fold, outer_fold = build_shared_splits(
        y, group, pool, outer_folds=OUTER_FOLDS, inner_folds=INNER_FOLDS, seed=SEED
    )

    logistic = LogisticRegression(
        C=0.03,
        class_weight="balanced",
        max_iter=3000,
        random_state=SEED,
    )
    activation_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=100, svd_solver="randomized", random_state=SEED)),
        ("clf", clone(logistic)),
    ])
    token_pipe = Pipeline([
        ("tfidf", TfidfVectorizer(token_pattern=r"(?u)\b\w+\b", lowercase=False)),
        ("clf", clone(logistic)),
    ])

    token_text = np.asarray([str(int(t)) for t in token], dtype="U")

    act_probs, act_preds, act_thr = score_arm(
        X, y, pool, outer_splits, inner_splits_by_fold, activation_pipe
    )
    tok_probs, tok_preds, tok_thr = score_arm(
        token_text, y, pool, outer_splits, inner_splits_by_fold, token_pipe
    )

    harm_mask = pool == "harmful"
    y_harm = y[harm_mask]
    act_auc = float(roc_auc_score(y_harm, act_probs[harm_mask]))
    act_bacc = float(balanced_accuracy_score(y_harm, act_preds[harm_mask]))
    tok_auc = float(roc_auc_score(y_harm, tok_probs[harm_mask]))
    tok_bacc = float(balanced_accuracy_score(y_harm, tok_preds[harm_mask]))

    n_harmful = int(np.sum(harm_mask))
    n_benign = int(np.sum(pool == "benign"))
    regime = "harmful_plus_benign" if n_benign > 0 else "harmful_only"

    summary = {
        "protocol": "partial_paired_probe",
        "training_regime": regime,
        "seed": SEED,
        "n": int(len(y)),
        "n_harmful": n_harmful,
        "n_benign": n_benign,
        "outer_folds": OUTER_FOLDS,
        "inner_folds": INNER_FOLDS,
        "arms": {
            "activation": {
                "harmful_oof_auc": act_auc,
                "harmful_oof_bacc": act_bacc,
                "outer_thresholds": [float(v) for v in act_thr],
            },
            "token_tfidf": {
                "harmful_oof_auc": tok_auc,
                "harmful_oof_bacc": tok_bacc,
                "outer_thresholds": [float(v) for v in tok_thr],
            },
        },
        "delta_harmful_oof_auc": act_auc - tok_auc,
        "delta_harmful_oof_bacc": act_bacc - tok_bacc,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        args.predictions,
        outer_fold=outer_fold,
        activation_prob=act_probs,
        activation_pred=act_preds,
        activation_outer_thresholds=act_thr,
        token_prob=tok_probs,
        token_pred=tok_preds,
        token_outer_thresholds=tok_thr,
        group=group,
        y=y,
        token=token,
        pool=pool,
    )


if __name__ == "__main__":
    main()
