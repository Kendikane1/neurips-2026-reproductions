"""Build the pinned harness tasks against verified, local benchmark splits."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import re
import shutil
import tempfile

# Tuple of harness YAML, Hub source, configuration directory and scored examples.
TASKS = {
    "piqa": ("piqa/piqa.yaml", "ybisk/piqa", "plain_text", 1838),
    "hellaswag": ("hellaswag/hellaswag.yaml", "Rowan/hellaswag", "data", 10042),
    "arc_easy": ("arc/arc_easy.yaml", "allenai/ai2_arc", "ARC-Easy", 2376),
    "arc_challenge": ("arc/arc_challenge.yaml", "allenai/ai2_arc", "ARC-Challenge", 1172),
    "winogrande": ("winogrande/default.yaml", "allenai/winogrande", "winogrande_xl", 1267),
    "lambada_openai": ("lambada/lambada_openai.yaml", "EleutherAI/lambada_openai", "default", 5153),
    "lambada_standard": ("lambada/lambada_standard.yaml", "cimec/lambada", "plain_text", 5153),
    "truthfulqa_mc2": ("truthfulqa/truthfulqa_mc2.yaml", "truthfulqa/truthful_qa", "multiple_choice", 817),
    "gsm8k_cot_llama": ("gsm8k/gsm8k-cot-llama.yaml", "openai/gsm8k", "main", 1319),
}
MANIFEST_SHA = "85e9ec9aca7024095932d947ab2056b91af6c76ccd8a12686e835e1c09587289"


def prepare(root, destination):
    from lm_eval.tasks import TaskManager
    import lm_eval.tasks

    if importlib.metadata.version("lm_eval") != "0.4.5":
        raise ValueError("Expected lm-eval 0.4.5")
    data = (root / "manifest.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != MANIFEST_SHA:
        raise ValueError("Benchmark manifest changed")
    manifest = json.loads(data)
    upstream = Path(lm_eval.tasks.__file__).parent
    for name in sorted({Path(row[0]).parent for row in TASKS.values()} | {Path("mmlu/default")}):
        shutil.copytree(upstream / name, destination / name)
    configs = [(path, repo, config) for path, repo, config, _ in TASKS.values()]
    mmlu = "hails/mmlu_no_train"
    subjects = sorted({f["file"].split("/")[0] for f in manifest[mmlu]["files"]})
    if len(subjects) != 57:
        raise ValueError("Expected 57 MMLU subjects")
    configs.extend((f"mmlu/default/mmlu_{s}.yaml", mmlu, s) for s in subjects)
    for path, repo, config in configs:
        files = {}
        for entry in manifest[repo]["files"]:
            parts = Path(entry["file"]).parts
            if parts[0] != config:
                continue
            split = parts[1].split("-")[0]
            local = root / repo / manifest[repo]["revision"] / entry["file"]
            with local.open("rb") as f:
                if hashlib.file_digest(f, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError(f"Dataset changed: {local}")
            files.setdefault(split, []).append(str(local))
        leaf = destination / path
        # Preserve original templates, custom Python callbacks, examples and metrics.
        body = re.sub(r'''(?m)^["']?dataset_(?:name|path)["']?:.*\n''', "", leaf.read_text())
        leaf.write_text(body.rstrip() + "\ndataset_path: parquet\ndataset_name: null\ndataset_kwargs: " +
                        json.dumps({"data_files": files}) + "\n")
    return TaskManager(include_defaults=False, include_path=str(destination))


def check(root):
    from lm_eval.tasks import get_task_dict

    with tempfile.TemporaryDirectory() as folder:
        manager = prepare(root, Path(folder))
        loaded = get_task_dict([*TASKS, "mmlu"], manager)
        counts = {}
        def count(tree):
            for name, task in tree.items():
                if isinstance(task, dict):
                    count(task)
                else:
                    counts[name] = len(task.eval_docs)
        count(loaded)
        for task, (_, _, _, expected) in TASKS.items():
            if counts.get(task) != expected:
                raise ValueError(f"{task}: {counts.get(task)} rows, expected {expected}")
        mmlu = {k: v for k, v in counts.items() if k.startswith("mmlu_")}
        if len(counts) != 66 or len(mmlu) != 57 or sum(mmlu.values()) != 14042:
            raise ValueError(f"Unexpected task inventory: {counts}")
        print(json.dumps({"eval_examples": counts, "mmlu_total": sum(mmlu.values())}, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path)
    check(parser.parse_args().datasets.resolve())
