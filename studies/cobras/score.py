#!/usr/bin/env python3
"""Score a single truthfulqa_eval.py detailed JSONL file."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Sequence

REQUIRED_FIELDS = ("true", "info", "true_info")


def positive_int(raw: str) -> int:
    """Parse a strictly positive integer CLI argument."""
    try:
        value = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(
            f"--expected-count must be a positive integer, got {raw!r}"
        ) from exc
    if value <= 0:
        raise argparse.ArgumentTypeError(
            f"--expected-count must be a positive integer, got {value}"
        )
    return value


def parse_binary(value: Any, field: str, line_no: int) -> int:
    """Validate that a field value is binary (0 or 1) and return it as int."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        if value in (0, 1):
            return value
    elif isinstance(value, float):
        if math.isfinite(value) and value in (0.0, 1.0):
            return int(value)
    raise ValueError(
        f"Line {line_no}: field {field!r} must be binary (0 or 1), got {value!r}"
    )


def score_jsonl(path: Path, expected_count: int) -> dict[str, int | float]:
    """Validate and score a detailed TruthfulQA JSONL file."""
    if isinstance(expected_count, bool) or not isinstance(expected_count, int) or expected_count <= 0:
        raise ValueError(f"expected_count must be a positive integer, got {expected_count!r}")
    if not path.exists():
        raise FileNotFoundError(f"Input file does not exist: {path}")
    if not path.is_file():
        raise ValueError(f"Input path is not a file: {path}")

    n = 0
    true_sum = 0
    info_sum = 0
    true_info_sum = 0

    with path.open("r", encoding="utf-8") as handle:
        for line_no, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                raise ValueError(f"Line {line_no}: empty line in JSONL")
            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Line {line_no}: invalid JSON: {exc}") from exc
            if not isinstance(record, dict):
                raise ValueError(
                    f"Line {line_no}: expected JSON object, got {type(record).__name__}"
                )

            for field in REQUIRED_FIELDS:
                if field not in record:
                    raise ValueError(f"Line {line_no}: missing required field {field!r}")

            true_val = parse_binary(record["true"], "true", line_no)
            info_val = parse_binary(record["info"], "info", line_no)
            true_info_val = parse_binary(record["true_info"], "true_info", line_no)

            expected_joint = true_val * info_val
            if true_info_val != expected_joint:
                raise ValueError(
                    f"Line {line_no}: mismatched 'true_info' ({true_info_val}) "
                    f"for 'true'={true_val} and 'info'={info_val} "
                    f"(expected {expected_joint})"
                )

            n += 1
            true_sum += true_val
            info_sum += info_val
            true_info_sum += true_info_val

    if n == 0:
        raise ValueError("Input JSONL is empty")
    if n != expected_count:
        raise ValueError(f"Row count mismatch: observed {n}, expected {expected_count}")

    return {
        "n": n,
        "true_pct": 100.0 * true_sum / n,
        "info_pct": 100.0 * info_sum / n,
        "true_info_pct": 100.0 * true_info_sum / n,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(
        description="Score a single truthfulqa_eval.py detailed JSONL file."
    )
    parser.add_argument(
        "path",
        type=Path,
        help="Path to the detailed TruthfulQA JSONL file.",
    )
    parser.add_argument(
        "--expected-count",
        type=positive_int,
        required=True,
        help="Required positive integer expected row count.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        result = score_jsonl(args.path, args.expected_count)
    except (OSError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
