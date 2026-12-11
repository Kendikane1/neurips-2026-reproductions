"""Summarize six verified arm directories after all four accuracy groups complete.

Each arm directory contains manifest.json, result.json, and score subdirectories
named standard, truthfulqa, mmlu, gsm8k containing the score_checkpoint receipts.
"""
import argparse
import json
import hashlib
import math
from pathlib import Path
import re
import statistics

from benchmark_tasks import MANIFEST_SHA, TASKS
from pilot import MODEL, MODEL_SHA, SOURCE

METRICS = {
    "arc_easy": "acc_norm,none", "arc_challenge": "acc_norm,none", "hellaswag": "acc_norm,none",
    "piqa": "acc_norm,none", "winogrande": "acc,none", "lambada_openai": "acc,none",
    "lambada_standard": "acc,none", "truthfulqa_mc2": "acc,none", "mmlu": "acc,none",
    "gsm8k_cot_llama": "exact_match,flexible-extract",
}
GROUP_TASKS = {
    "standard": ["piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "lambada_openai", "lambada_standard"], "truthfulqa": ["truthfulqa_mc2"], "mmlu": ["mmlu"],
    "gsm8k": ["gsm8k_cot_llama"],
}


def load(path):
    return json.loads(path.read_text())


def read_arm(directory):
    arm = load(directory / "result.json")
    manifest = load(directory / "manifest.json")
    method, seed = arm["method"], arm["seed"]
    if (manifest["model_revision"], manifest["source"], manifest["method"], manifest["seed"]) != (
            MODEL_SHA, SOURCE, method, seed):
        raise ValueError(f"Inconsistent run manifest: {directory}")
    expected = load(Path(__file__).with_name("table2_calibration.json"))
    if method not in ("rsq", "quarot") or type(seed) is not int or str(seed) not in expected["seeds"]:
        raise ValueError(f"Unexpected method or seed in {directory}")
    if (manifest["model"], manifest["calibration"], manifest["test_sha256"], manifest["evaluation_windows"]) != (
            MODEL, expected["seeds"][str(seed)], expected["test_sha256"], expected["evaluation_windows"]):
        raise ValueError(f"Model, calibration or evaluation windows differ in {directory}")
    if (arm["layers"], arm["three_bit_projections"]) != (32, 224):
        raise ValueError(f"Incomplete Llama-3-8B quantization in {directory}")
    if not re.fullmatch(r"[0-9a-f]{64}", arm["checkpoint_sha256"]) or arm["checkpoint_bytes"] <= 0:
        raise ValueError(f"Missing checkpoint identity in {directory}")
    accuracy = {}
    for group, tasks in GROUP_TASKS.items():
        receipt = load(directory / group / "completed.json")
        if (receipt["method"], receipt["seed"], receipt["checkpoint_sha256"], receipt["data_manifest_sha256"],
            receipt["model"], receipt["source"], receipt["group"]) != (
                method, seed, arm["checkpoint_sha256"], MANIFEST_SHA, MODEL_SHA, SOURCE, group):
            raise ValueError(f"Run or scoring inputs differ in {directory / group}")
        payload = (directory / group / "metrics.json").read_bytes()
        if hashlib.sha256(payload).hexdigest() != receipt["metrics_sha256"]:
            raise ValueError(f"Scoring output checksum mismatch in {directory / group}")
        raw = json.loads(payload)
        for task in tasks:
            if task == "mmlu":
                subjects = {k:v for k,v in raw["n-samples"].items() if k.startswith("mmlu_") and k in raw["n-shot"]}
                expected = {k: v for k, v in load(Path(__file__).with_name("benchmark_preflight.json"))["evaluated_split_rows"].items()
                            if k.startswith("mmlu_")}
                if ({k: v["effective"] for k, v in subjects.items()} != expected
                        or any(raw["n-shot"][k] != 5 for k in subjects)):
                    raise ValueError("Incomplete five-shot MMLU")
                score = raw["groups"][task][METRICS[task]]
            else:
                if raw["n-samples"][task]["effective"] != TASKS[task][3]:
                    raise ValueError(f"Incomplete {task}")
                if raw["n-shot"][task] != (8 if task == "gsm8k_cot_llama" else 0):
                    raise ValueError(f"Unexpected shot count: {task}")
                score = raw["results"][task][METRICS[task]]
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid accuracy for {task}")
            accuracy[task] = score
    ppl = arm["wikitext2_ppl"]
    if not math.isfinite(ppl) or ppl < 1:
        raise ValueError("Invalid perplexity")
    return dict(method=method, seed=seed, calibration=manifest["calibration"],
                test_sha256=manifest["test_sha256"], scores=accuracy, ppl=ppl,
                accuracy_pct=100 * statistics.mean(accuracy.values()),
                author_rounded_accuracy_pct=round(100 * statistics.mean(round(s, 4) for s in accuracy.values()), 1))


def aggregate(paths):
    records = [read_arm(p) for p in paths]
    arms = {(r["method"], r["seed"]): r for r in records}
    keys = {(m,s) for m in ["rsq","quarot"] for s in range(3)}
    if len(records) != 6 or set(arms) != keys:
        raise ValueError("Expected exactly one complete run for each method and seed")
    metrics = ["ppl", "accuracy_pct", "author_rounded_accuracy_pct"]
    summaries = {}
    for method in ["quarot", "rsq", "rsq_minus_quarot"]:
        summaries[method] = {}
        for metric in metrics:
            values = [arms["rsq",s][metric] - arms["quarot",s][metric] if method == "rsq_minus_quarot"
                      else arms[method,s][metric] for s in range(3)]
            summaries[method][metric] = dict(seeds=values, mean=statistics.mean(values),
                                             population_sd=statistics.pstdev(values))
    return dict(runs=records, summaries=summaries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", type=Path, nargs=6)
    print(json.dumps(aggregate(parser.parse_args().arm), indent=2, allow_nan=False))
