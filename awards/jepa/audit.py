"""Offline verifier and data exporter. Every run is indexed by dataset, training seed and arm."""

import csv
import io
import json
import math
import re
import shlex
import statistics
import zipfile
from hashlib import sha256
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REV = "3176215b2d1613fd56d7b7eb99f8126aad9bc9cb"
SEEDS = {"cifar10": [0, 1, 2], "cifar100": [0, 7, 42, 123, 314], "stl10": [0, 1, 2]}
ARMS = ("standard", "residualpred")
DATA = json.loads((ROOT / "dataset_inputs.json").read_bytes())["datasets"]
PAPER = json.loads((ROOT / "author_records.json").read_bytes())["datasets"]


def check(ok, message):
    if not ok:
        raise ValueError(message)


def validate_command(args, d, s, a):
    tag = f"{d}_{a}_d4_seed{s}"
    flags = [v for v in args if v.startswith("--")]
    check(
        flags
        == [
            "--config",
            "--dataset",
            "--root_path",
            "--predictor_type",
            "--pred_depth",
            "--seed",
            "--enc_mask_scale_low",
            "--enc_mask_scale_high",
            "--tag",
            "--folder",
            "--checkpoint_freq",
        ],
        tag + " unexpected flags",
    )
    for k, v in dict(
        config=f"configs/{d}_vits{8 if d == 'stl10' else 4}_ep100.yaml",
        dataset=d,
        tag=tag,
        seed=str(s),
        predictor_type=a,
        pred_depth="4",
        enc_mask_scale_low="0.8",
        enc_mask_scale_high="0.9",
        checkpoint_freq="0",
    ).items():
        check(
            args.count("--" + k) == 1 and args[args.index("--" + k) + 1] == v,
            tag + " " + k,
        )
    check(
        not set(args).intersection(
            [
                "--epochs",
                "--no_zero_init",
                "--beta_init",
                "--use_sigreg",
                "--use_vicreg",
            ]
        ),
        tag + " overrides",
    )


def inspect_run(z, path):
    r = json.loads(z.read(path))
    d, s, a = r["dataset"], r["seed"], r["arm"]
    tag = f"{d}_{a}_d4_seed{s}"
    prefix = path[: -len("endpoint.json")]
    check(
        prefix.endswith("/" + tag + "/") and d in SEEDS and s in SEEDS[d] and a in ARMS,
        path,
    )
    check(
        r["epochs"] == 100 and r["pilot"] is False and r["revision"] == REV,
        tag + " incomplete or wrong source",
    )
    check(
        r["data_sha256"] == DATA[d]["archive_sha256"] and "H100" in r["gpu"],
        tag + " input or device",
    )

    def read(suffix):
        return z.read(prefix + suffix)

    log = read("train.log").decode()
    cmd = read("command.txt").decode().strip()
    check(cmd == log.splitlines()[0].strip(), tag + " command/log conflict")
    args = shlex.split(cmd)
    validate_command(args, d, s, a)
    check(
        list(map(int, re.findall("^INFO:root:Epoch ([0-9]+)$", log, re.M)))
        == list(range(1, 101)),
        tag + " epoch order",
    )
    check(
        "Training complete." in log and "Failed linear probe" not in log,
        tag + " training error",
    )
    raw = read(tag + "_metrics.json")
    check(sha256(raw).hexdigest() == r["metrics_sha256"], tag + " metrics hash")
    metrics = json.loads(raw)
    cfg = metrics["config"].copy()
    check(
        (
            cfg.pop("predictor_type"),
            cfg["dataset"],
            cfg["pred_depth"],
            cfg["effective_pred_depth"],
            cfg["model_name"],
            cfg["patch_size"],
            cfg["crop_size"],
            cfg["enc_mask_scale"],
        )
        == (
            a,
            d,
            4,
            4,
            "vit_small",
            8 if d == "stl10" else 4,
            96 if d == "stl10" else 32,
            [0.8, 0.9],
        ),
        tag + " config",
    )
    check(
        cfg["pred_mask_scale"] == [0.15, 0.2]
        and cfg["beta_init"] == 10.0
        and cfg["sigreg_lambda"] == 0
        and cfg["vicreg_var_weight"] == cfg["vicreg_cov_weight"] == 0,
        tag + " variant settings",
    )
    cfg.pop("predictor_trainable_params")
    params = read(tag + "_params.yaml").decode()
    for line in [
        "batch_size: 128",
        "epochs: 100",
        "linear_probe_epochs: 50",
        "linear_probe_lr: 0.1",
        "probe_every: 10",
        "warmup: 10",
        "use_bfloat16: true",
        "load_checkpoint: false",
        "num_enc_masks: 1",
        "num_pred_masks: 4",
        "beta_init: 10.0",
        "lr: 0.001",
        "start_lr: 0.0002",
        "final_lr: 1.0e-06",
        "weight_decay: 0.04",
        "final_weight_decay: 0.4",
        "checkpoint_freq: 0",
        "predictor_type: " + a,
        "write_tag: " + tag,
        "dataset: " + d,
    ]:
        check(
            sum(x.strip() == line for x in params.splitlines()) == 1, tag + " " + line
        )
    params = [
        l
        for l in params.splitlines()
        if not l.strip().startswith(
            ("folder:", "root_path:", "write_tag:", "predictor_type:")
        )
    ]
    probes = metrics["probe_acc"]
    logged = re.findall(
        r"Probe acc at epoch (\d+): test=([.0-9]+), train=([.0-9]+)", log
    )
    check(
        [int(t[0]) for t in logged] == list(range(10, 101, 10)), tag + " missing probe"
    )
    series = []
    for e, te, tr in logged:
        v = probes["epoch_" + e]
        check(
            (te, tr) == tuple(f"{v[k]:.4f}" for k in ("test_acc", "train_acc")),
            tag + " probe disagreement",
        )
        check(
            all(0 <= v[k] <= 1 for k in ("test_acc", "train_acc")),
            tag + " accuracy range",
        )
        series.append(
            dict(
                epoch=int(e),
                test_pct=round(v["test_acc"] * 100, 6),
                train_pct=round(v["train_acc"] * 100, 6),
            )
        )
    health = json.loads(read(tag + "_health.json"))
    check(
        health["status"] == "COMPLETE"
        and health["epoch"] == 100
        and health["latest_probe_acc"] == r["probe"]["test_acc"]
        and probes["epoch_100"] == r["probe"]
        and re.fullmatch("[a-f0-9]{64}", r["checkpoint_sha256"]),
        tag + " final receipt",
    )
    check(
        health["tag"] == tag
        and health["predictor_type"] == a
        and health["total_epochs"] == 100,
        tag + " health mismatch",
    )
    steps = 820 if d == "stl10" else 390
    masks = []
    for i, row in enumerate(
        csv.DictReader(io.StringIO(read(tag + "_r0.csv").decode()))
    ):
        check(
            (int(row["epoch"]), int(row["itr"])) == (i // steps + 1, i % steps)
            and math.isfinite(float(row["loss"])),
            tag + " training step",
        )
        sizes = (float(row["mask-A"]), float(row["mask-B"]))
        check(all(math.isfinite(x) and x > 0 for x in sizes), tag + " mask size")
        masks.append(sizes)
    check(len(masks) == 100 * steps, tag + " incomplete CSV")
    return (
        dict(
            dataset=d,
            seed=s,
            arm=a,
            attempt=prefix.split("/")[0],
            metrics_sha256=r["metrics_sha256"],
            checkpoint_sha256=r["checkpoint_sha256"],
            log_sha256=sha256(log.encode()).hexdigest(),
            gpu=r["gpu"],
            elapsed_seconds=round(r["elapsed_seconds"], 3),
            steps=len(masks),
            alerts="|".join(x.split(":")[0] for x in health["alerts"]),
            series=series,
        ),
        (cfg, params, read("packages.txt"), r["gpu"]),
        masks,
    )


def export(archive, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    runs = {}
    settings = {}
    masks = {}
    with zipfile.ZipFile(archive) as z:
        check(len(set(z.namelist())) == len(z.namelist()), "duplicate archive path")
        endpoints = sorted(p for p in z.namelist() if p.endswith("/endpoint.json"))
        for p in endpoints:
            r, c, m = inspect_run(z, p)
            key = r["dataset"], r["seed"], r["arm"]
            check(key not in runs, "multiple completed runs for " + str(key))
            runs[key] = r
            settings[key] = c
            masks[key] = m
        folders = {
            p.rsplit("/", 1)[0] + "/"
            for p in z.namelist()
            if p.count("/") == 2 and not p.startswith("image/configs/")
        }
        interrupted = sorted(f for f in folders if f + "endpoint.json" not in endpoints)
        for folder in interrupted:
            check(
                folder == "stl-s2-01/stl10_residualpred_d4_seed2/",
                "unclassified partial run " + folder,
            )
    expected = {(d, s, a) for d in SEEDS for s in SEEDS[d] for a in ARMS}
    check(set(runs) == expected, "unexpected run coverage")
    check(
        len({r["checkpoint_sha256"] for r in runs.values()}) == len(runs),
        "duplicate checkpoint receipt",
    )
    summary = {}
    pairs = []
    curves = []
    for d, seeds in SEEDS.items():
        ds = []
        for s in seeds:
            k, l = [(d, s, a) for a in ARMS]
            check(settings[k] == settings[l], f"{d}/{s}: protocol mismatch")
            u, v = [runs[t]["series"][-1]["test_pct"] for t in (k, l)]
            ds.append(
                dict(
                    dataset=d,
                    seed=s,
                    standard=u,
                    residualpred=v,
                    gain_pp=round(v - u, 6),
                    different_mask_sizes=sum(
                        a != b for a, b in zip(masks[k], masks[l])
                    ),
                    steps=len(masks[k]),
                )
            )
            for t in (k, l):
                r = runs[t]
                curves.extend(
                    dict(dataset=d, seed=s, arm=t[-1], **item) for item in r["series"]
                )
        pairs += ds
        stats = {
            k: dict(
                mean=round(statistics.mean(x[k] for x in ds), 6),
                sd=round(statistics.stdev(x[k] for x in ds), 6),
            )
            for k in ("standard", "residualpred", "gain_pp")
        }
        drops = [
            statistics.mean(p["gain_pp"] for p in ds if p["seed"] != s) for s in seeds
        ]
        summary[d] = dict(
            **stats,
            leave_one_out=[round(min(drops), 6), round(max(drops), 6)],
            positives=sum(x["gain_pp"] > 0 for x in ds),
            n=len(ds),
            paper={a: PAPER[d][a]["mean_pct"] for a in ARMS},
        )
    for name, rows in [
        ("pairs", pairs),
        ("curves", curves),
        (
            "runs",
            [{k: v for k, v in r.items() if k != "series"} for r in runs.values()],
        ),
    ]:
        with (out / (name + ".csv")).open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
    result = dict(summary=summary, pairs=pairs, curves=curves, excluded=interrupted)
    (out / "results.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n"
    )
    (out / "data.js").write_text(
        "const STUDY="
        + json.dumps(result, separators=(",", ":"), allow_nan=False)
        + ";\n"
    )
    for d, x in summary.items():
        print(d, x["n"], "pairs", x["gain_pp"])
    return result
