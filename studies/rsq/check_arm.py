"""Validate a complete scored checkpoint against the requested Table 2 arm."""
import argparse
import json
from pathlib import Path

from summarize_table2 import read_arm


def check(directory, method, seed):
    record = read_arm(directory)
    if (record["method"], record["seed"]) != (method, seed):
        raise ValueError("Unexpected method or calibration seed")
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("method", choices=("quarot", "rsq"))
    parser.add_argument("seed", type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    print(json.dumps(check(args.directory, args.method, args.seed), indent=2, allow_nan=False))
