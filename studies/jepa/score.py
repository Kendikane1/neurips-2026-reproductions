"""Read epoch-100 author records directly from the pinned Git objects."""
import argparse
import json
import math
import statistics
import subprocess
from pathlib import Path

REVISION = "3176215b2d1613fd56d7b7eb99f8126aad9bc9cb"
SEEDS = {"cifar10": (0, 1, 2), "cifar100": (0, 7, 42, 123, 314), "stl10": (0, 1, 2)}


def summarize(repo):
    datasets = {}
    for dataset, seeds in SEEDS.items():
        arms = datasets[dataset] = {}
        for arm in ("standard", "residualpred"):
            values = {}
            for seed in seeds:
                path = f"results/cifar_stl/100ep/{dataset}/{arm}_seed{seed}_metrics.json"
                source = subprocess.check_output(["git", "-C", repo, "show", f"{REVISION}:{path}"])
                metric = json.loads(source)["probe_acc"]["epoch_100"]["test_acc"]
                if isinstance(metric, bool) or not math.isfinite(metric) or not 0 <= metric <= 1:
                    raise ValueError(f"Invalid test accuracy in {path}")
                values[seed] = 100 * metric
            arms[arm] = {"seed_pct": values, "mean_pct": statistics.mean(values.values()),
                         "sample_sd_pct": statistics.stdev(values.values())}
    return {"source_commit": REVISION, "scope": "author record reanalysis", "datasets": datasets}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    print(json.dumps(summarize(parser.parse_args().checkout), indent=2))
