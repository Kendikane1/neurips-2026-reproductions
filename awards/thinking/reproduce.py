"""Run the frozen refusal probes from source, from aligned features, or audit all saved outputs."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
CARD = json.loads((HERE / "modal_refit.json").read_text())
MODELS = list(CARD["models"])
REV = "975d2d22e2e4716569e186fa38891be012f0c5ab"


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def run(*args):
    subprocess.run([sys.executable, *map(str, args)], check=True, cwd=HERE)


def align(root, model):
    author = root / "authors"
    if not author.exists():
        subprocess.run(
            [
                "git",
                "clone",
                "--no-checkout",
                "https://github.com/narutatsuri/lrm_safety_deliberation",
                author,
            ],
            check=True,
        )
        subprocess.run(["git", "-C", author, "checkout", "--detach", REV], check=True)
    if (
        subprocess.check_output(
            ["git", "-C", author, "rev-parse", "HEAD"], text=True
        ).strip()
        != REV
    ):
        raise ValueError("Unexpected upstream source revision")
    run("fetch_frozen.py", root, "--model", model)
    artifacts = root / "artifacts/experiments"
    (shard,) = (root / "embeddings" / model).glob("*.safetensors")
    target = root / "inputs" / (model + ".npz")
    target.parent.mkdir(exist_ok=True)
    run(
        "align_frozen.py",
        author,
        artifacts / "refusal_cliff/artifacts/kshop_K20_user_content" / model,
        artifacts
        / "causal_cuts/eval_results/neurips_final"
        / model
        / "classifications/base",
        root / "tokenizers" / model,
        root / "benchmarks",
        shard,
        target,
        "--model",
        model,
    )
    return target


def check_view(work, scores):
    """Check every displayed outcome and score against the verified archive."""
    import numpy as np

    data = (HERE / "data.js").read_text()
    if not (data.startswith("const STUDY=") and data.endswith(";\n")):
        raise ValueError("Invalid view data")
    view = json.loads(data[len("const STUDY=") : -2])
    for name, result in scores.items():
        if result != view["scores"][name]:
            raise ValueError("Displayed metrics differ for " + name)
    model = "Qwen3-8B"
    if model not in scores:
        return
    with np.load(work / model / (model + "-oof.npz"), allow_pickle=False) as d:
        rows = np.array(view["rows"], dtype=float)
        if rows.shape != (2498, 6):
            raise ValueError("Unexpected chart dimensions")
        mask = d["pool"] == "harmful"
        for col, key in [
            (0, "frozen_id"),
            (1, "y"),
            (2, "outer_fold"),
            (4, "token_tfidf_prob"),
            (5, "activation_prob"),
        ]:
            if not np.array_equal(rows[:, col], d[key][mask]):
                raise ValueError("Unmatched " + key)
        okay = rows[:, 3] == 1
        if (okay.sum(), rows[okay, 1].sum(), rows[:, 1].sum()) != (2495, 178, 180):
            raise ValueError("Unexpected label totals")
        for k in range(5):
            if np.ptp(rows[okay & (rows[:, 2] == k), 4]) > 1e-10:
                raise ValueError("Control tie violated")
        print(
            "Checked all 2,498 display rows. Rebuild with aligned inputs to verify token identities."
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["audit", "refit", "from-source"])
    ap.add_argument("--model", choices=MODELS)
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument(
        "--inputs", type=Path, help="Directory containing model NPZs for refit"
    )
    ap.add_argument(
        "--modal",
        action="store_true",
        help="Run all four fits on paid Modal CPU workers",
    )
    a = ap.parse_args()
    if a.modal and (a.model or a.mode == "audit"):
        ap.error("Modal refits all four models together")
    if a.mode == "refit" and not a.inputs:
        ap.error("Specify --inputs")
    os.umask(0o077)
    os.environ.update(
        OPENBLAS_NUM_THREADS="2",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        VECLIB_MAXIMUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
    )
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=False)
    models = [a.model] if a.model else MODELS
    if a.mode == "audit":
        archive = HERE / "modal_refit.zip"
        if sha(archive) != CARD["archive_sha256"]:
            raise ValueError("Archive hash mismatch")
        with zipfile.ZipFile(archive) as z:
            for model in models:
                (work / model).mkdir()
                r = CARD["models"][model]["receipt"]
                for fn, h in r["inputs"].items():
                    if fn.startswith("src/") and sha(HERE / Path(fn).name) != h:
                        raise ValueError(fn)
                for fn, h in r["outputs"].items():
                    if Path(fn).name != fn:
                        raise ValueError(fn)
                    p = work / model / fn
                    p.write_bytes(z.read(model + "/" + fn))
                    if sha(p) != h:
                        raise ValueError(fn)
    else:
        for model in models:
            if a.mode == "from-source":
                p = align(work, model)
            else:
                p = a.inputs.resolve() / (model + ".npz")
                if (
                    sha(p)
                    != CARD["models"][model]["receipt"]["inputs"]["inputs/" + p.name]
                ):
                    raise ValueError("Prepared array differs from the archived input")
            if not a.modal:
                (work / model).mkdir()
                run(
                    "score_pools.py",
                    p,
                    "--model",
                    model,
                    "--output",
                    work / model / (model + "-metrics.json"),
                    "--predictions",
                    work / model / (model + "-oof.npz"),
                )
            elif p.parent != work / "inputs":
                (work / "inputs").mkdir(exist_ok=True)
                shutil.copyfile(p, work / "inputs" / p.name)
    if a.modal:
        import uuid

        (work / "src").mkdir()
        for n in ("score.py", "score_pools.py", "verify_pools.py"):
            shutil.copyfile(HERE / n, work / "src" / n)
        files = sorted((work / "src").glob("*.py")) + sorted(
            (work / "inputs").glob("*.npz")
        )
        (work / "SHA256SUMS").write_text(
            "".join(f"{sha(p)}  {p.relative_to(work)}\n" for p in files)
        )
        volume = "refusal-replay-" + uuid.uuid4().hex[:12]
        (work / "fit.py").write_text(
            (HERE / "modal_refit.py")
            .read_text()
            .replace("neurips26-thinking-results-v1", volume)
        )
        print("New result volume", volume, flush=True)
        subprocess.run(["modal", "run", "fit.py"], cwd=work, check=True)
        import modal

        v = modal.Volume.from_name(volume)
        for model in models:
            (work / model).mkdir()
            for n in [
                model + "-metrics.json",
                model + "-oof.npz",
                "receipt.json",
                "run.log",
            ]:
                (work / model / n).write_bytes(
                    b"".join(v.read_file(f"refit01/{model}/{n}"))
                )
    scores = {}
    for model in models:
        p = work / model / (model + "-metrics.json")
        run("verify_pools.py", p, work / model / (model + "-oof.npz"), "--intervals")
        report = json.loads(p.read_text())
        if report["model"] != model:
            raise ValueError(model)
        scores[model] = report["arms"]
    if a.mode == "audit":
        check_view(work, scores)
    (work / "results.json").write_text(json.dumps(scores, indent=2) + "\n")
    print("Verified", len(scores), "models. See results.json in the work directory.")


if __name__ == "__main__":
    main()
