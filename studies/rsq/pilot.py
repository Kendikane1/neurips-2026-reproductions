"""Run a reduced paired RSQ feasibility check in an offline, prepared author checkout."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

SOURCE = "1a7cf31d09ff69ac2c3c4c5e9da48d70aabd7996"
MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
MODEL_SHA = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"


def verify_arm(log_path, layer_count):
    """Check the pinned GPTQ logger's layer and projection records."""
    projections = {
        "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
        "mlp.up_proj", "mlp.gate_proj", "mlp.down_proj",
    }
    layers = []
    finished = False
    with log_path.open(errors="replace") as log:
        for raw in log:
            line = raw.strip()
            layer = re.fullmatch(r"Layer (\d+):", line)
            if layer:
                if int(layer[1]) != len(layers):
                    raise ValueError(f"Unexpected layer order in {log_path}")
                layers.append([])
            module = re.fullmatch(r"(\S+)\.module, bit=(\d+)", line)
            if module:
                if not layers or module[2] != "3":
                    raise ValueError(f"Unexpected quantization record: {line}")
                layers[-1].append(module[1])
            if "Skipping quanitize for layer" in line or "NaN in weights" in line:
                raise ValueError(f"Invalid quantization in {log_path}: {line}")
            if line == "-----GPTQ Quantization Done-----":
                finished = True
    if not finished or len(layers) != layer_count or any(
        len(entries) != len(projections) or set(entries) != projections for entries in layers
    ):
        raise ValueError(f"Incomplete quantization evidence in {log_path}")
    return {"layers": layer_count, "three_bit_projections": sum(map(len, layers))}


def commands(label):
    common = [sys.executable, "fake_quant/main.py", "--model", MODEL, "--rotate", "--w_bits", "3",
              "--w_clip", "--seed", "0", "--cal_dataset", "wikitext2", "--eval_dataset", "wikitext2",
              "--nsamples", "8", "--train_seqlen", "512", "--skip_wiki_eval"]
    for method in ("quarot", "rsq"):
        args = common + ["--save_name", f"pilot_{label}_{method}"]
        if method == "rsq":
            args += ["--offload_activations", "--expand_factor", "8", "--min_value", "0.005",
                     "--max_value", "1", "--module_input_weighting_yaml",
                     "fake_quant/configs/input_weighting/attncon.yaml"]
        yield args


def probe_gpu():
    import torch
    import quiptools_cuda  # Required by the upstream entry point, including for GPTQ.
    from fast_hadamard_transform import hadamard_transform

    probe = torch.ones((1, 4096), device="cuda", dtype=torch.float16)
    transformed = hadamard_transform(probe, 1 / 64)
    torch.cuda.synchronize()
    if not torch.isfinite(transformed).all() or transformed[0, 0].item() != 64:
        raise RuntimeError("Hadamard kernel failed its known-input check")
    return {"device": torch.cuda.get_device_name(), "torch": torch.__version__, "cuda": torch.version.cuda}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkout", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    run_name = args.output.resolve().name
    argv = list(commands(run_name))
    manifest = {"scope": "reduced quantizer execution only", "source": SOURCE, "model": MODEL,
                "revision": MODEL_SHA, "commands": argv}
    repo = args.checkout.resolve()
    sha = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()
    if sha != SOURCE or subprocess.run(["git", "-C", repo, "diff", "--quiet", SOURCE]).returncode:
        raise ValueError("Use a clean checkout at the specified author revision")
    if not args.execute:
        print(json.dumps(manifest, indent=2))
        return
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    from huggingface_hub import snapshot_download
    # The author accepts a model ID. Confirm its offline default ref resolves to our pin.
    snapshot = Path(snapshot_download(MODEL, local_files_only=True))
    if snapshot.name != MODEL_SHA:
        raise ValueError(f"Offline model ref resolves to {snapshot.name}, expected {MODEL_SHA}")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    for shard in set(index["weight_map"].values()):
        if not (snapshot / shard).is_file():
            raise FileNotFoundError(snapshot / shard)
    from datasets import load_dataset
    from transformers import AutoTokenizer

    AutoTokenizer.from_pretrained(MODEL, use_fast=False, local_files_only=True)
    for split, fingerprint in {"train": "7c4dea6941cc4a0a", "test": "7ccd6deaa4fc56e5"}.items():
        data = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)
        if data._fingerprint != fingerprint:
            raise ValueError(f"Unexpected WikiText-2 {split} fingerprint: {data._fingerprint}")
    # Release the probe's CUDA context before either quantizer starts.
    gpu = subprocess.check_output(
        [sys.executable, "-c", "from pilot import probe_gpu; import json; print(json.dumps(probe_gpu()))"],
        cwd=Path(__file__).resolve().parent, text=True,
    )
    manifest.update(json.loads(gpu))
    manifest["damping_policy"] = "Single author damping attempt; propagate factorization failures."
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    layers = json.loads((snapshot / "config.json").read_text())["num_hidden_layers"]
    receipts = {}
    for cmd in argv:
        name = cmd[cmd.index("--save_name") + 1]
        log_path = args.output / f"{name}.log"
        start = time.monotonic()
        with log_path.open("w") as log:
            subprocess.run(cmd, cwd=repo, stdout=log, stderr=subprocess.STDOUT, check=True)
        evidence = verify_arm(log_path, layers)
        evidence["wall_seconds"] = time.monotonic() - start
        receipts[name] = evidence
        (args.output / f"{name}.json").write_text(json.dumps(evidence, indent=2))
    (args.output / "completed.json").write_text(json.dumps(
        {"completed_arms": ["quarot", "rsq"], "evidence": receipts}, indent=2
    ))


if __name__ == "__main__":
    main()
