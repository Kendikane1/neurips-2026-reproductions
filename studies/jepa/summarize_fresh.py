"""Aggregate only full-budget epoch-100 runs, using one paired difference per seed."""
import json
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
ARMS = ("standard", "residualpred")
SEEDS = {"cifar10": [0, 1, 2], "cifar100": [0, 7, 42, 123, 314], "stl10": [0, 1, 2]}


def read(name):
    return json.loads((ROOT / name).read_text())


def summarize(dataset):
    authors = read("author_records.json")
    paper = authors["datasets"][dataset]
    scores = {}
    if dataset == "cifar10":
        for arm in ARMS:
            r = read(f"cifar10_{arm}_seed0.json")
            assert (r["source_revision"], r["epoch"], r["predictor"], r["seed"]) == (
                authors["source_commit"], 100, arm, 0)
            scores[0, arm] = 100 * r["probe"]["test_acc"]
        records = [r for r in read("modal_six_verified.json")["runs"] if r["dataset"] == dataset]
    else:
        records = read(f"modal_{dataset}_verified.json")["runs"]
    for r in records:
        assert r["dataset"] == dataset and r["revision"] == authors["source_commit"]
        assert not r["pilot"] and r["epochs"] == 100 and r["probe_epochs"] == 10
        key = (r["seed"], r["arm"])
        assert key not in scores
        scores[key] = r["probe"]["test_acc"] * 100
    seeds = SEEDS[dataset]
    assert set(scores) == {(s, a) for s in seeds for a in ARMS}
    assert all(0 <= x <= 100 for x in scores.values())
    paired = {a: [scores[s, a] for s in seeds] for a in ARMS}
    paired["gain_pp"] = [scores[s, "residualpred"] - scores[s, "standard"] for s in seeds]
    result = {"seeds": seeds}
    for name, xs in paired.items():
        result[name] = {"per_seed": [round(x, 6) for x in xs], "mean": round(mean(xs), 6),
                        "sample_sd": round(stdev(xs), 6)}
    gain = paired["gain_pp"]
    reference = paper["residualpred"]["mean_pct"] - paper["standard"]["mean_pct"]
    result["paper_gain_pp"] = round(reference, 6)
    result["gain_minus_paper_pp"] = round(mean(gain) - reference, 6)
    result["positive_pairs"] = sum(x > 0 for x in gain)
    result["mean_gain_exceeds_larger_arm_sd"] = mean(gain) > max(stdev(paired[a]) for a in ARMS)
    result["arm_ranges_disjoint"] = min(paired["residualpred"]) > max(paired["standard"])
    return result


if __name__ == "__main__":
    print(json.dumps({d: summarize(d) for d in SEEDS}, indent=2, allow_nan=False))
