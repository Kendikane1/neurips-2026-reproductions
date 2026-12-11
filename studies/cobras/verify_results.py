"""Recompute every published TruthfulQA run from row IDs and binary judge outputs."""
import csv
import gzip
import json
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def verify(folder):
    folds = json.loads((folder / "truthfulqa_folds.json").read_text())["folds"]
    expected = {i: f["fold"] for f in folds for i in f["original_row_ids_in_generation_order"]}
    assert len(expected) == 817
    with (folder / "modal_scores.csv").open() as stream:
        summaries = list(csv.DictReader(stream))
    def key(row):
        return (row["method"], float(row["horizon_or_strength"]), int(row["seed"]))
    records = defaultdict(dict)
    with gzip.open(folder / "judged_rows.csv.gz", "rt") as stream:
        for row in csv.DictReader(stream):
            i, fold, truth, info = [int(row[k]) for k in ("row_id", "fold", "truth", "information")]
            group = records[key(row)]
            if i in group or expected.get(i) != fold or truth not in (0, 1) or info not in (0, 1):
                raise ValueError(f"Invalid or repeated held-out row for {key(row)}")
            group[i] = (truth, info)
    keys = {key(row) for row in summaries}
    if len(summaries) != 81 or len(keys) != 81 or keys != set(records):
        raise ValueError("Expected 81 distinct run summaries")
    for row in summaries:
        cells = records[key(row)]
        if set(cells) != expected.keys() or int(row["questions"]) != len(expected):
            raise ValueError("Incomplete question coverage")
        values = (sum(t for t, _ in cells.values()), sum(i for _, i in cells.values()),
                  sum(t * i for t, i in cells.values()))
        for label, count in zip(("truth", "information", "both"), values):
            if int(row[label]) != count or abs(float(row[label + "_pct"]) - count * 100 / len(expected)) > 1e-9:
                raise ValueError(f"Published {label} differs in {key(row)}")
    print(f"{len(keys)} complete runs, {sum(map(len, records.values())):,} held-out judgments")
    for method, strength in (("COBRAS", 0.6), ("SphericalSteer", 1.0), ("COBRAS", 0.65), ("COBRAS", 0.5)):
        values = [100 * sum(t * i for t, i in records[(method, strength, s)].values()) / len(expected)
                  for s in (42, 43, 44)]
        print(f"{method} {strength:g}: {statistics.mean(values):.2f}% ± {statistics.stdev(values):.2f} pp (sample SD)")


if __name__ == "__main__":
    verify(HERE)
