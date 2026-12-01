"""Fetch the Table 2 benchmark splits and verify Hub digests and row counts.

Run with Python 3.11+, pyarrow and curl. Outputs are local Parquet files and
a JSON receipt. Revisions are reproduction pins selected for lm-eval 0.4.5.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

import pyarrow.parquet as parquet


# Include train/dev data when the harness initializes a sampler from that split.
SOURCES = {
    "ybisk/piqa": ("142c51238b3ca2bc61e9a075913871b8b600e8e1", ["plain_text/*/*.parquet"]),
    "Rowan/hellaswag": ("218ec52e09a7e7462a5400043bb9a69a41d06b76", ["data/*.parquet"]),
    "allenai/ai2_arc": ("210d026faf9955653af8916fad021475a3f00453", ["ARC-*/*.parquet"]),
    "allenai/winogrande": ("01e74176c63542e6b0bcb004dcdea22d94fb67b5", ["winogrande_xl/*.parquet"]),
    "EleutherAI/lambada_openai": ("900124bf3b8235c6daf21033af9948b3f07346c4", ["default/test/*.parquet"]),
    "cimec/lambada": ("5953bd97664b64b95754f299b2309ecfbfbe81b9",
                      ["plain_text/test-*.parquet", "plain_text/validation-*.parquet"]),
    "truthfulqa/truthful_qa": ("741b8276f2d1982aa3d5b832d3ee81ed3b896490", ["multiple_choice/*.parquet"]),
    "hails/mmlu_no_train": ("b2e1ec9aa795adafe68e8e983248dbd4b52a1c60", ["*/*.parquet"]),
    "openai/gsm8k": ("740312add88f781978c0658806c59bc2815b9866", ["main/*.parquet"]),
}


def curl(url, *args):
    return subprocess.check_output(["curl", "--fail", "--silent", "--show-error", "--location",
                                    "--retry", "2", "--max-time", "120", *args, url])


def checksum(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verified_digest(path, item):
    digest = checksum(path)
    if path.stat().st_size != item["size"]:
        raise ValueError(f"Size mismatch: {path}")
    if "lfs" in item:
        valid = digest == item["lfs"]["sha256"]
    else:
        git_blob = hashlib.sha1(f"blob {item['size']}\0".encode())
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                git_blob.update(block)
        valid = git_blob.hexdigest() == item["blobId"]
    if not valid:
        raise ValueError(f"Hub object mismatch: {path}")
    return digest


def stage_file(root, repo, revision, item):
    name = item["rfilename"]
    path = root / repo / revision / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        with tempfile.NamedTemporaryFile(dir=path.parent) as temp:
            curl(f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}", "-o", temp.name)
            verified_digest(Path(temp.name), item)
            # Hard link makes the complete, checked file visible in a single operation.
            try:
                path.hardlink_to(temp.name)
            except FileExistsError:
                pass  # A concurrent fetch published first. Verify its bytes below.
    digest = verified_digest(path, item)
    info = parquet.ParquetFile(path)
    return dict(file=name, sha256=digest, rows=info.metadata.num_rows)


def stage(root):
    manifest = {}
    for repo, (revision, patterns) in SOURCES.items():
        data = json.loads(curl(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}?blobs=true"))
        if data["sha"] != revision:
            raise ValueError(f"Unexpected Hub revision: {repo}")
        files = [f for f in data["siblings"] if any(Path(f["rfilename"]).match(p) for p in patterns)]
        files.sort(key=lambda f: f["rfilename"])
        if not files:
            raise ValueError(f"No matching files: {repo}")
        with ThreadPoolExecutor(max_workers=4) as pool:
            records = list(pool.map(lambda f: stage_file(root, repo, revision, f), files))
        manifest[repo] = dict(revision=revision, files=records)
        print(repo, len(records), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    manifest = stage(args.output.resolve())
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
