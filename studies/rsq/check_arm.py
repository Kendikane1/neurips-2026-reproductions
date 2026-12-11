"""Validate a complete scored checkpoint against the requested Table 2 arm."""
import argparse
import json
import re
from pathlib import Path

from pilot import MODEL
from summarize_table2 import load, read_arm


def check(directory, method, seed):
    expected = load(Path(__file__).with_name("table2_calibration.json"))
    result = load(directory / "result.json")
    manifest = load(directory / "manifest.json")
    if (result["method"], result["seed"]) != (method, seed):
        raise ValueError("Unexpected method or calibration seed")
    if (manifest["model"], manifest["calibration"], manifest["test_sha256"], manifest["evaluation_windows"]) != (
        MODEL, expected["seeds"][str(seed)], expected["test_sha256"], expected["evaluation_windows"]
    ):
        raise ValueError("Calibration or test windows differ from the registered inputs")
    if (result["layers"], result["three_bit_projections"]) != (32, 224):
        raise ValueError("Incomplete Llama-3-8B quantization")
    if not re.fullmatch(r"[0-9a-f]{64}", result["checkpoint_sha256"]) or result["checkpoint_bytes"] <= 0:
        raise ValueError("Missing checkpoint identity")
    return read_arm(directory)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("method", choices=("quarot", "rsq"))
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.method, args.seed), indent=2, allow_nan=False))
