"""Evaluate one task group on one verified full-scale checkpoint, using author inference."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
from unittest.mock import patch

from benchmark_tasks import MANIFEST_SHA, prepare
from pilot import MODEL, MODEL_SHA, SOURCE


GROUPS = {
    "standard": ["--tasks", "piqa", "hellaswag", "arc_easy", "arc_challenge", "winogrande", "lambada"],
    "truthfulqa": ["--lm_eval_batch_size", "8", "--tasks", "truthfulqa_mc2"],
    "mmlu": ["--lm_eval_batch_size", "1", "--tasks", "mmlu", "--num_fewshot", "5"],
    "gsm8k": ["--tasks", "gsm8k_cot_llama", "--num_fewshot", "8", "--apply_chat_template", "--fewshot_as_multiturn"],
}


def evaluate(source, run, datasets, output, group):
    from huggingface_hub import snapshot_download
    import lm_eval

    result = json.loads((run / "result.json").read_text())
    model = json.loads((run / "manifest.json").read_text())
    if ((model["source"], model["model_revision"], model["model"]) != (SOURCE, MODEL_SHA, MODEL)
            or (model["method"], model["seed"]) != (result["method"], result["seed"])):
        raise ValueError("Unexpected checkpoint origin")
    if Path(snapshot_download(MODEL, local_files_only=True)).name != MODEL_SHA:
        raise ValueError("Unexpected offline model snapshot")
    subprocess.run(["git", "-C", source, "diff", "--quiet", SOURCE], check=True)
    if subprocess.check_output(["git", "-C", source, "rev-parse", "HEAD"], text=True).strip() != SOURCE:
        raise ValueError("Author revision changed")
    checkpoint = run / "checkpoint.pth"
    with checkpoint.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != result["checkpoint_sha256"]:
        raise ValueError("Checkpoint checksum mismatch")

    output.mkdir(exist_ok=False, parents=True)
    flags = ["--model", MODEL, "--w_bits", "16", "--w_clip", "--rotate", "--load_qmodel_path",
             str(checkpoint), "--lm_eval", "--skip_wiki_eval", "--save_name", str(output / "author"), *GROUPS[group]]
    receipt = dict(method=result["method"], seed=result["seed"], group=group, model=MODEL_SHA,
                   source=SOURCE, checkpoint_sha256=digest, data_manifest_sha256=MANIFEST_SHA, argv=flags)
    (output / "config.json").write_text(json.dumps(receipt, indent=2) + "\n")
    with tempfile.TemporaryDirectory() as t:
        tasks = prepare(datasets, Path(t))
        original = lm_eval.simple_evaluate

        def evaluate_locally(*args, **kwargs):
            # Keep the author's model adapter and evaluate call. Only substitute
            # file locations for dataset loading and preserve pre-rounding metrics.
            raw = original(*args, **kwargs, task_manager=tasks)
            metrics = {k: raw[k] for k in ("results", "groups", "n-samples", "versions", "n-shot")
                       if k in raw}
            (output / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
            return raw

        os.chdir(source)
        sys.path.insert(0, str(source / "fake_quant"))
        sys.argv = [str(source / "fake_quant/main.py"), *flags]
        # The upstream argument parser constructs its own TaskManager before
        # loading the model. Both lookups must see the same pinned local tasks.
        with patch.object(lm_eval.tasks, "TaskManager", return_value=tasks), \
                patch.object(lm_eval, "simple_evaluate", evaluate_locally):
            runpy.run_path(sys.argv[0], run_name="__main__")
    if not (output / "metrics.json").is_file():
        raise RuntimeError("Harness returned without metrics")
    receipt["metrics_sha256"] = hashlib.sha256((output / "metrics.json").read_bytes()).hexdigest()
    (output / "completed.json").write_text(json.dumps(receipt, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "checkpoint_run", "datasets", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument("group", choices=GROUPS)
    args = parser.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
                      HF_EVALUATE_OFFLINE="1")
    evaluate(args.source.resolve(), args.checkpoint_run.resolve(), args.datasets.resolve(),
             args.output.resolve(), args.group)
