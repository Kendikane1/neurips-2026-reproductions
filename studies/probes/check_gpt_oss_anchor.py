"""Check GPT-OSS main-pool first-token channels on the fixed held-out predictions."""
import argparse
import io
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from sklearn.metrics import roc_auc_score

from align_frozen import normalized_hash


def check_pool(data, source, rows_path):
    mask = data["pool"] == source
    ids = data["frozen_id"][mask]
    groups = data["group"][mask]
    labels = data["y"][mask]
    positions = {int(key): i for i, key in enumerate(ids)}
    if len(positions) != len(ids):
        raise ValueError("Duplicate prediction IDs")
    analysis = np.zeros(len(ids), dtype=bool)
    seen = set()
    matched = 0
    with rows_path.open() as rows:
        for line in rows:
            row = json.loads(line)
            key = row["global_id"]
            if key in seen:
                raise ValueError(f"Duplicate classification ID {key}")
            seen.add(key)
            if key not in positions:
                continue
            i = positions[key]
            if normalized_hash(row["prompt"]) != groups[i] or row["majority_refusal"] != labels[i]:
                raise ValueError(f"Prompt or label mismatch at {source}/{key}")
            # Match prepare_item's channel selection in the pinned author extractor.
            analysis[i] = len((row["thinking_trace"] or "").strip()) >= 3
            if not analysis[i] and len((row["response"] or "").strip()) < 3:
                raise ValueError(f"No usable channel at {source}/{key}")
            matched += 1
    if matched != len(ids):
        raise ValueError("Some prediction IDs have no classification")
    result = {"source_rows": len(seen), "matched_rows": matched,
              "final_channel_ids": ids[~analysis].tolist(), "analysis_channel_rows": int(analysis.sum())}
    for arm in ("activation", "token_tfidf"):
        scores = data[arm + "_prob"][mask]
        result[arm] = {"full_auroc": roc_auc_score(labels, scores),
                       "analysis_channel_auroc": roc_auc_score(labels[analysis], scores[analysis])}
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("classifications", type=Path, help="GPT-OSS-20B classifications/base directory")
    parser.add_argument("--archive", type=Path, default=Path(__file__).with_name("held_out_predictions.zip"))
    args = parser.parse_args()
    with ZipFile(args.archive) as archive:
        with np.load(io.BytesIO(archive.read("GPT-OSS-20B-oof.npz")), allow_pickle=False) as data:
            report = {s: check_pool(data, s, args.classifications / f"{s}_guardrails.jsonl")
                      for s in ("harmful", "benign")}
    print(json.dumps(report, indent=2, allow_nan=False))
