"""Verify all 20 Modal endpoints without cloud access or loading checkpoints."""
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import re
import shlex
import zipfile

from summarize_fresh import ARMS, ROOT, SEEDS, read, summarize


def audit(z, dataset, seed, arm, receipt):
    prefix = {"cifar10": "c10", "cifar100": "c100", "stl10": "stl"}[dataset]
    tag = f"{dataset}_{arm}_d4_seed{seed}"
    attempt = receipt.get("attempt", f"{prefix}-s{seed}-01")
    base = f"{attempt}/{tag}/"
    endpoint = json.loads(z.read(base + "endpoint.json"))
    assert (endpoint["dataset"], endpoint["seed"], endpoint["arm"], endpoint["epochs"],
            endpoint["pilot"]) == (dataset, seed, arm, 100, False)
    assert all(receipt[k] == v for k, v in endpoint.items())
    assert endpoint["data_sha256"] == read("dataset_inputs.json")["datasets"][dataset]["archive_sha256"]
    args = shlex.split(z.read(base + "command.txt").decode())
    for key, val in {"dataset": dataset, "tag": tag, "predictor_type": arm, "seed": str(seed),
                     "pred_depth": "4", "enc_mask_scale_low": "0.8", "enc_mask_scale_high": "0.9"}.items():
        assert args[args.index("--" + key) + 1] == val
    assert "--epochs" not in args
    log = z.read(base + "train.log")
    assert hashlib.sha256(log).hexdigest() == receipt["train_log_sha256"]
    assert list(map(int, re.findall(rb"^INFO:root:Epoch (\d+)$", log, re.M))) == list(range(1, 101))
    assert b"Training complete." in log and b"Failed linear probe" not in log
    metrics = z.read(base + tag + "_metrics.json")
    assert hashlib.sha256(metrics).hexdigest() == endpoint["metrics_sha256"]
    data = json.loads(metrics)
    cfg = data["config"]
    assert cfg.pop("predictor_type") == arm
    cfg.pop("predictor_trainable_params")
    probes = data["probe_acc"]
    assert probes["epoch_100"] == endpoint["probe"]
    logged = re.findall(r"Probe acc at epoch (\d+): test=([.0-9]+), train=([.0-9]+)", log.decode())
    assert [int(row[0]) for row in logged] == list(range(10, 101, 10))
    for e, test, train in logged:
        probe = probes["epoch_" + e]
        assert (test, train) == tuple(format(probe[k], ".4f") for k in ("test_acc", "train_acc"))
    steps = 820 if dataset == "stl10" else 390
    masks = []
    with z.open(base + tag + "_r0.csv") as stream:
        for i, row in enumerate(csv.DictReader(io.TextIOWrapper(stream))):
            assert (int(row["epoch"]), int(row["itr"])) == (i // steps + 1, i % steps)
            assert math.isfinite(float(row["loss"]))
            masks.append(row["mask-A"] + "," + row["mask-B"] + "\n")
    assert len(masks) == steps * 100 == receipt["steps"]
    assert hashlib.sha256("".join(masks).encode()).hexdigest() == receipt["mask_size_sequence_sha256"]
    return cfg, z.read(base + "packages.txt"), masks


def main():
    if not __debug__:
        raise RuntimeError("Use Python without -O so all checks are enabled")
    with zipfile.ZipFile(ROOT / "modal_evidence.zip") as z:
        assert z.testzip() is None
        for dataset, seeds in SEEDS.items():
            report = read("modal_six_verified.json" if dataset == "cifar10" else f"modal_{dataset}_verified.json")
            records = {(r["seed"], r["arm"]): r for r in report["runs"] if r["dataset"] == dataset}
            for seed in seeds:
                if dataset == "cifar10" and seed == 0:
                    continue  # COSMA receipts are handled by summarize_fresh.
                a, b = [audit(z, dataset, seed, arm, records[seed, arm]) for arm in ARMS]
                assert a[:2] == b[:2]
                differences = sum(x != y for x, y in zip(a[2], b[2]))
                if dataset != "cifar10":
                    assert differences == report["steps_with_different_mask_sizes"][str(seed)]
                print(dataset, seed, differences, "steps with different mask sizes")
            assert summarize(dataset) == read("fresh_results.json")[dataset]


if __name__ == "__main__":
    main()
