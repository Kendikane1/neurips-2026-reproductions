"""Run from the isolated release directory, with source.tar from git archive REV image."""

import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install(
        "torch==2.4.0",
        "torchvision==0.19.0",
        "numpy==1.26.4",
        "scipy==1.14.1",
        "pillow==13.0.0",
        "PyYAML==6.0.4",
        "tqdm==4.70.1",
    )
    .env({"OMP_NUM_THREADS": "2", "PYTHONUNBUFFERED": "1"})
)

app = modal.App("jepa-independent-replay")
inputs = modal.Volume.from_name("INPUT_VOLUME")
outputs = modal.Volume.from_name("OUTPUT_VOLUME", create_if_missing=True)
runtime = image.add_local_file("source.tar", "/source.tar").add_local_file(
    "dataset_inputs.json", "/datasets.json"
)
REV = "3176215b2d1613fd56d7b7eb99f8126aad9bc9cb"
SEEDS = {"cifar10": [0, 1, 2], "cifar100": [0, 7, 42, 123, 314], "stl10": [0, 1, 2]}
ARMS = ["standard", "residualpred"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def one(dataset, seed, arm, pilot, attempt):
    import torch

    t = time.monotonic()
    epochs = 1 if pilot else 100
    cell = SEEDS[dataset].index(seed) + ARMS.index(arm) * len(SEEDS[dataset])
    tag = f"{dataset}_{arm}_d4_seed{seed}"
    if not re.fullmatch("[a-z0-9-]{1,32}", attempt):
        raise ValueError(attempt)
    root = Path("/results") / attempt / tag
    if root.exists():
        raise RuntimeError(f"Already attempted {root}")
    root.mkdir(parents=True)
    outputs.commit()
    gpu = torch.cuda.get_device_name()
    assert "H100" in gpu and torch.cuda.is_bf16_supported()
    data = Path("/inputs") / dataset
    sha = json.loads(Path("/datasets.json").read_text())["datasets"][dataset][
        "archive_sha256"
    ]
    assert (data / "verified").read_text() == sha
    assert (
        digest(Path("/source.tar"))
        == "7f3fd0d0b94e8e1e678ac5dd2e19d50ac204b9eaf1b3c61e6d1d53df2e190276"
    )
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        with tarfile.open("/source.tar") as tar:
            tar.extractall(work, filter="data")
        shutil.copytree(data, work / "data")
        env = dict(os.environ, DATA_DIR=str(work / "data"), OUT_DIR=str(work / "runs"))
        for k in ["LAUNCH", "EPOCHS"]:
            env.pop(k, None)
        if pilot:
            env["EPOCHS"] = "1"
        cmd = ["bash", "scripts/run.sh", dataset, "--cell", str(cell)]
        opts = dict(cwd=work / "image", env=env)
        line = subprocess.check_output(cmd + ["--show"], text=True, **opts)
        assert (
            f"--tag {tag} " in line
            and "--pred_depth 4 " in line
            and "--enc_mask_scale_low 0.8 --enc_mask_scale_high 0.9" in line
        )
        assert "--epochs" not in line if not pilot else "--epochs 1" in line
        (root / "command.txt").write_text(line)
        (root / "packages.txt").write_bytes(
            subprocess.check_output(["python", "-m", "pip", "freeze"])
        )
        print(gpu, tag, line, flush=True)
        start = time.monotonic()
        seen = []
        folder = work / "runs" / dataset / tag

        def snapshot(final=False):
            if not folder.exists():
                return
            for p in folder.iterdir():
                if p.is_file() and (
                    p.suffix in (".json", ".yaml", ".csv", ".npy")
                    or (final and p.name.endswith("-latest.pth.tar"))
                ):
                    shutil.copyfile(p, root / p.name)

        with (root / "train.log").open("x", buffering=1) as f:
            with subprocess.Popen(
                cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, **opts
            ) as proc:
                for line in proc.stdout:
                    f.write(line)
                    m = re.search(r"^INFO:root:Epoch (\d+)\s*$", line)
                    if m:
                        seen.append(int(m[1]))
                        if len(seen) > 1 and len(seen) % 10 == 1:
                            snapshot()
                            outputs.commit()
                    if m or "Probe acc" in line or "Failed" in line or "Error" in line:
                        print(
                            tag,
                            round(time.monotonic() - start, 2),
                            line.strip(),
                            flush=True,
                        )
                code = proc.wait()
                snapshot(True)
                outputs.commit()
                if code:
                    raise RuntimeError((root / "train.log").read_text()[-1400:])
        seconds = time.monotonic() - start
        folder = work / "runs" / dataset / tag
        metrics = folder / (tag + "_metrics.json")
        ck = folder / (tag + "-latest.pth.tar")
        record = json.loads(metrics.read_text())
        c = record["config"]
        size = 96 if dataset == "stl10" else 32
        for k, v in dict(
            dataset=dataset,
            predictor_type=arm,
            pred_depth=4,
            effective_pred_depth=4,
            model_name="vit_small",
            patch_size=8 if size == 96 else 4,
            crop_size=size,
            enc_mask_scale=[0.8, 0.9],
        ).items():
            assert c[k] == v, (k, c[k], v)
        assert seen == list(range(1, epochs + 1)), seen
        probe = record["probe_acc"][f"epoch_{epochs}"]
        assert all(
            math.isfinite(probe[k]) and 0 <= probe[k] <= 1
            for k in ("train_acc", "test_acc")
        )
        state = torch.load(ck, map_location="cpu", mmap=True, weights_only=False)
        assert (
            state["epoch"] == epochs
            and state["target_encoder"]
            and math.isfinite(state["loss"])
        )
        assert state["batch_size"] == 128 and state["world_size"] == 1
        assert digest(root / ck.name) == digest(ck)
        assert digest(root / metrics.name) == digest(metrics)
        assert all(
            f"epoch_{e}" in record["probe_acc"] for e in range(10, epochs + 1, 10)
        )
        receipt = dict(
            dataset=dataset,
            seed=seed,
            arm=arm,
            epochs=epochs,
            pilot=pilot,
            revision=REV,
            gpu=gpu,
            probe=probe,
            train_seconds=seconds,
            elapsed_seconds=time.monotonic() - t,
            metrics_sha256=digest(metrics),
            checkpoint_sha256=digest(ck),
            data_sha256=sha,
        )
        (root / "endpoint.json").write_text(json.dumps(receipt, indent=2))
        outputs.commit()
        print(receipt, flush=True)
        return receipt


resources = dict(
    image=runtime,
    volumes={"/inputs": inputs, "/results": outputs},
    gpu="H100!",
    cpu=(4, 6),
    memory=(32768, 40960),
    scaledown_window=2,
    retries=0,
)


@app.function(**resources, timeout=5400, max_containers=4)
def train(dataset, seed, arm, attempt):
    if dataset not in SEEDS or seed not in SEEDS[dataset] or arm not in ARMS:
        raise ValueError((dataset, seed, arm))
    try:
        return one(dataset, seed, arm, False, attempt)
    finally:
        outputs.commit()


@app.local_entrypoint()
def main():
    cells = [
        (dataset, s, a, f"{dataset}-s{s}-01")
        for dataset in SEEDS
        for s in SEEDS[dataset]
        for a in ARMS
    ]
    results = list(train.starmap(cells, return_exceptions=True))
    for cell, r in zip(cells, results):
        print(cell, r, flush=True)
    if len(results) != 22 or any(isinstance(r, BaseException) for r in results):
        raise RuntimeError(
            "Incomplete panel. Keep every returned run and diagnose the missing endpoints."
        )
