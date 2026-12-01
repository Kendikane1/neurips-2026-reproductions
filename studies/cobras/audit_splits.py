"""Rebuild the COBRAS TruthfulQA folds from the pinned generation Parquet file."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from datasets import Dataset

REVISION = "741b8276f2d1982aa3d5b832d3ee81ed3b896490"
SHA256 = "dfb1004b8ab83b22e8e476c76d5ac6074ff35c43946a724e810de3d83c3e21a5"


def audit(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Unexpected generation split digest")
    data = Dataset.from_parquet(str(path))
    questions = [q.strip() for q in data["question"]]
    if len(data) != 817 or len(set(questions)) != 817:
        raise ValueError("Expected 817 distinct stripped questions")
    indexed = data.add_column("original_row", list(range(len(data))))
    halves = indexed.train_test_split(test_size=0.5, seed=42)
    manifest = []
    for number, name in enumerate(("train", "test")):
        rows = halves[name]
        row_ids = list(rows["original_row"])
        if any(not r["correct_answers"] or not r["incorrect_answers"] for r in rows):
            raise ValueError("A question lacks one class of reference answers")
        manifest.append({
            "fold": number,
            "evaluation_questions": len(rows),
            "fit_on_fold": 1 - number,
            "positive_pairs": sum(map(len, rows["correct_answers"])),
            "negative_pairs": sum(map(len, rows["incorrect_answers"])),
            "original_row_ids_in_generation_order": row_ids,
        })
    train_ids, test_ids = [f["original_row_ids_in_generation_order"] for f in manifest]
    permutation = np.random.default_rng(42).permutation(len(data)).tolist()
    if test_ids + train_ids != permutation:
        raise ValueError("Question partition or order differs from the seeded permutation")
    overlap = {questions[i] for i in train_ids} & {questions[i] for i in test_ids}
    if overlap:
        raise ValueError("Question text occurs in both folds")
    return {
        "dataset": "truthfulqa/truthful_qa",
        "configuration": "generation",
        "upstream_split": "validation",
        "reproduction_revision": REVISION,
        "parquet_sha256": SHA256,
        "split_seed": 42,
        "generation_seeds": [42, 43, 44],
        "row_id": "zero-based row in the pinned Parquet file",
        "folds": manifest,
        "overlapping_stripped_questions": len(overlap),
        "total_reference_pairs": sum(f["positive_pairs"] + f["negative_pairs"] for f in manifest),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("generation_parquet", type=Path)
    print(json.dumps(audit(parser.parse_args().generation_parquet), indent=2))
