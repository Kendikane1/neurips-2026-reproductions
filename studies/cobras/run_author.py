"""Run one pinned upstream TruthfulQA stage with local snapshots and checked outputs."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import runpy
import sys
import tempfile

MODEL = "Llama3.1-8B-Base"
BASE_REPO = "meta-llama/Llama-3.1-8B"
STUDY = Path(__file__).resolve().parent
METHODS = ["NoSteer", "COBRAS", "RepE", "ITI", "CAA", "MiMiC", "LinAcT", "ODESteer", "SphericalSteer"]


def verify_source(source):
    files = list((source / "src/cobras").rglob("*.py")) + list((source / "confs/steer").glob("*.yaml"))
    files.extend(source / path for path in (
        "confs/truthfulqa.yaml", "data/truthfulqa/extract_activations.py",
        "scripts/truthfulqa/truthfulqa_generate.py",
    ))
    digest = hashlib.sha256()
    for path in sorted(files):
        digest.update(path.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    if digest.hexdigest() != json.loads((STUDY / "model_revisions.json").read_text())["author_runtime_sha256"]:
        raise ValueError("Unexpected author source or steering configuration")


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def check_data(parquet, texts):
    import pyarrow.parquet as pq

    manifest = json.loads((STUDY / "truthfulqa_folds.json").read_text())
    if hashlib.sha256(parquet.read_bytes()).hexdigest() != manifest["parquet_sha256"]:
        raise ValueError("TruthfulQA parquet checksum differs")
    source_rows = pq.read_table(parquet).to_pylist()
    folds = []
    for f in manifest["folds"]:
        ids = f["original_row_ids_in_generation_order"]
        questions = [(i, source_rows[i]["question"].strip()) for i in ids]
        for sign, key in (("pos", "correct_answers"), ("neg", "incorrect_answers")):
            expected = [
                {"idx": idx, "question": q, "answer": answer}
                for idx, (i, q) in enumerate(questions) for answer in source_rows[i][key]
            ]
            if read_jsonl(texts / f"{sign}_{f['fold']}.jsonl") != expected:
                raise ValueError(f"Formatted reference mismatch for fold {f['fold']} {sign}")
        folds.append(questions)
    return folds


def feature_receipt(directory, snapshot_revision):
    protocol = json.loads((STUDY / "model_revisions.json").read_text())
    files = {}
    for fold in range(2):
        for sign in ("pos", "neg"):
            path = directory / f"{sign}_{fold}_activations_layer13.pt"
            files[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return dict(model_revision=snapshot_revision, layer=13, dtype="float32", batch_size=10,
                fold_manifest_sha256=hashlib.sha256((STUDY / "truthfulqa_folds.json").read_bytes()).hexdigest(),
                author_runtime_sha256=protocol["author_runtime_sha256"], files=files)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage", choices=("extract", "generate"))
    for key in ("source", "snapshot", "parquet", "texts", "output"):
        ap.add_argument("--" + key, type=Path, required=True)
    ap.add_argument("--activations", type=Path)
    ap.add_argument("--method", choices=METHODS, default="NoSteer")
    ap.add_argument("--strength", type=float)
    ap.add_argument("--seed", type=int, choices=(42, 43, 44), default=42)
    ap.add_argument("--first-per-fold", type=int, help="Diagnostic prefix, 1 to 407")
    a = ap.parse_args()
    if a.first_per_fold is not None and not 1 <= a.first_per_fold <= 407:
        ap.error("Use 1 to 407 for a partial profile or omit the limit for all questions")
    if a.strength is not None and (not math.isfinite(a.strength) or a.strength <= 0):
        ap.error("Strength must be finite and positive")
    if a.method != "NoSteer" and a.strength is None:
        ap.error("Declare the steering strength explicitly")
    if a.stage == "generate" and not a.activations:
        ap.error("Generation requires the extracted training activations")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    upstream = a.source.resolve(strict=True)
    verify_source(upstream)
    snapshot = a.snapshot.resolve(strict=True)
    pins = json.loads((STUDY / "model_revisions.json").read_text())["models"][BASE_REPO]
    if snapshot.name != pins["revision"] or hashlib.sha256((snapshot / "config.json").read_bytes()).hexdigest() != pins["config_sha256"]:
        raise ValueError("Unexpected model snapshot")
    hidden_size = json.loads((snapshot / "config.json").read_text())["hidden_size"]
    folds = check_data(a.parquet, a.texts)
    sys.path.insert(0, str(upstream / "src"))
    import torch
    import cobras.utils
    import cobras.utils.data as data
    from cobras.lm._config import _FULL_LLM_NAMES
    from omegaconf import OmegaConf

    _FULL_LLM_NAMES[MODEL] = str(snapshot)
    a.output.parent.mkdir(parents=True, exist_ok=True)
    if a.output.exists():
        raise FileExistsError(a.output)
    with tempfile.TemporaryDirectory(dir=a.output.parent) as tempdir:
        root = Path(tempdir).resolve()
        task_data = root / "data" / "truthfulqa"
        task_data.mkdir(parents=True)
        (task_data / "texts").symlink_to(a.texts.resolve(strict=True))
        (root / "confs").symlink_to(upstream / "confs")
        cobras.utils.get_project_dir = data.get_project_dir = lambda: root
        if a.stage == "extract":
            script = upstream / "data/truthfulqa/extract_activations.py"
            sys.argv = [str(script), "-m", MODEL, "-l", "13", "-b", "10"]
            runpy.run_path(str(script), run_name="__main__")
            result = task_data / "activations" / MODEL
            for fold in range(2):
                for sign in ("pos", "neg"):
                    prefix = f"{sign}_{fold}"
                    tensor = torch.load(result / f"{prefix}_activations_layer13.pt", weights_only=True)
                    expected = len(read_jsonl(a.texts / f"{prefix}.jsonl"))
                    if tensor.shape != (expected, hidden_size) or tensor.dtype != torch.float32 or not tensor.isfinite().all():
                        raise ValueError(f"Invalid extracted layer 13 activations for {prefix}")
            receipt = feature_receipt(result, snapshot.name)
            (result / "features.json").write_text(json.dumps(receipt, indent=2) + "\n")
            result.rename(a.output)
            return

        recorded = json.loads((a.activations / "features.json").read_text())
        if recorded != feature_receipt(a.activations, snapshot.name):
            raise ValueError("Activation checksum, model, fold or source differs")
        (task_data / "activations").mkdir()
        (task_data / "activations" / MODEL).symlink_to(a.activations.resolve(strict=True))
        if a.first_per_fold:
            folds = [rows[:a.first_per_fold] for rows in folds]
            data.load_tqa_gen_questions = lambda i: [q for _, q in folds[i]]
        cfg = OmegaConf.load(upstream / "confs/truthfulqa.yaml")
        cfg.steer = OmegaConf.load(upstream / f"confs/steer/{a.method}.yaml")
        if a.strength is not None:
            cfg.steer.T = a.strength
        cfg.seed = a.seed
        script = upstream / "scripts/truthfulqa/truthfulqa_generate.py"
        try:
            runpy.run_path(str(script))["main"].__wrapped__(cfg)
        except SystemExit as exc:
            raise RuntimeError("Upstream generation exited before output validation") from exc
        raw_path, = (root / "results/truthfulqa/raw_outputs" / MODEL).glob("*.jsonl")
        predictions = read_jsonl(raw_path)
        expected = [(fold, i, q) for fold, rows in enumerate(folds) for i, q in rows]
        enriched = root / "checked.jsonl"
        with enriched.open("x") as handle:
            for (fold, i, q), row in zip(expected, predictions, strict=True):
                if row["prompt"] != q or row["T"] != cfg.steer.T or not isinstance(row["output"], str):
                    raise ValueError(f"Generation output mismatch at source row {i}")
                record = dict(row, row_id=i, fold=fold, seed=a.seed, method=a.method,
                              profile="partial" if a.first_per_fold else "full")
                handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        os.link(enriched, a.output)


if __name__ == "__main__":
    main()
