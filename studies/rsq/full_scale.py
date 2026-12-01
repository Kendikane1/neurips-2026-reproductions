"""Run one full Table 2 quantization and its held-out WikiText-2 evaluation."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import time

from check_calibration import check
from pilot import MODEL, MODEL_SHA, SOURCE, verify_arm


def write_record(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def command(method, seed, run):
    args = [sys.executable, "-u", "fake_quant/main.py", "--model", MODEL, "--rotate",
            "--w_bits", "3", "--w_clip", "--add_until_fail", "--seed", str(seed),
            "--nsamples", "256", "--train_seqlen", "4096", "--val_seqlen", "2048",
            "--cal_dataset", "wikitext2", "--eval_dataset", "wikitext2",
            "--save_qmodel_path", str(run / "checkpoint.pth"), "--save_name", run.name]
    if method == "rsq":
        args.extend(["--offload_activations", "--expand_factor", "8",
                     "--module_input_weighting_yaml", "fake_quant/configs/input_weighting/attncon.yaml",
                     "--min_value", "0.005", "--max_value", "1"])
    return args


def run_arm(source, run, method, seed):
    import torch
    from huggingface_hub import snapshot_download

    expected = json.loads(Path(__file__).with_name("table2_calibration.json").read_text())
    if json.loads(json.dumps(check(source))) != expected:
        raise ValueError("Calibration or test token IDs changed")
    subprocess.run(["git", "-C", source, "diff", "--quiet", SOURCE], check=True)
    snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    weights = json.loads((snapshot / "model.safetensors.index.json").read_text())["weight_map"]
    if snapshot.name != MODEL_SHA or not all((snapshot / p).is_file() for p in set(weights.values())):
        raise ValueError("Offline model snapshot is incomplete or has changed")
    gpu = subprocess.check_output(
        [sys.executable, "-c", "import json; from pilot import probe_gpu; print(json.dumps(probe_gpu()))"],
        cwd=Path(__file__).resolve().parent, text=True)
    args = command(method, seed, run)
    manifest = dict(method=method, seed=seed, model=MODEL, model_revision=MODEL_SHA, source=SOURCE,
                    calibration=expected["seeds"][str(seed)], test_sha256=expected["test_sha256"],
                    evaluation_windows=expected["evaluation_windows"], gpu=json.loads(gpu), argv=args)
    write_record(run / "manifest.json", manifest)
    log_path = run / "quantize.log"
    start = time.monotonic()
    with log_path.open("x") as log:
        subprocess.run(args, cwd=source, stdout=log, stderr=subprocess.STDOUT, check=True)
    layers = json.loads((snapshot / "config.json").read_text())["num_hidden_layers"]
    evidence = verify_arm(log_path, layers)
    with log_path.open(errors="replace") as log:
        scores = [float(m[1]) for line in log if (m := re.search(r"WIKITEXT2 PPL: (\S+)", line))]
    if len(scores) != 1 or not math.isfinite(scores[0]) or scores[0] < 1:
        raise ValueError(f"Invalid WikiText-2 score record: {scores}")
    path = run / "checkpoint.pth"
    sys.path.insert(0, str(source / "fake_quant"))
    # Only inspect the file written by this run of the pinned author code.
    state = torch.load(path, mmap=True, map_location="cpu", weights_only=False)
    quantizers = state["w_quantizers"]
    expected_modules = {key.removesuffix(".weight") + ".module" for key in weights
                        if key.endswith("_proj.weight") and key.startswith("model.layers.")}
    if len(expected_modules) != evidence["three_bit_projections"] or quantizers.keys() != expected_modules:
        raise ValueError("Checkpoint quantizer inventory differs from the original model")
    for name, quantizer in quantizers.items():
        if quantizer.bits != 3 or name + ".weight" not in state["model"]:
            raise ValueError(f"Incomplete 3-bit checkpoint entry: {name}")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    write_record(run / "result.json", dict(**evidence, method=method, seed=seed, wikitext2_ppl=scores[0],
                                           checkpoint_sha256=digest, checkpoint_bytes=path.stat().st_size,
                                           wall_seconds=time.monotonic()-start))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Existing unique run directory")
    parser.add_argument("method", choices=["quarot", "rsq"])
    parser.add_argument("seed", type=int, choices=[0, 1, 2])
    args = parser.parse_args()
    try:
        run_arm(args.source.resolve(), args.output.resolve(), args.method, args.seed)
    except Exception as exc:
        write_record(args.output / "failure.json", dict(type=type(exc).__name__, error=str(exc)))
        raise
