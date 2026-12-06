"""Fetch the pinned public inputs for one Table 1 model and verify file contents."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import ssl
from urllib.request import urlopen

import certifi
from huggingface_hub import hf_hub_download, snapshot_download


def verify(path, metadata):
    size = path.stat().st_size
    if size != metadata.get("size", size):
        raise ValueError(f"Unexpected size: {path}")
    digest = hashlib.sha256() if "sha256" in metadata else hashlib.sha1(f"blob {size}\0".encode())
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != metadata.get("sha256", metadata.get("git_blob")):
        raise ValueError(f"Checksum mismatch: {path}")


def main():
    manifest = json.loads(Path(__file__).with_name("frozen_sources.json").read_text())
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--model", required=True, choices=manifest["model_sources"])
    args = ap.parse_args()
    os.umask(0o077)
    model = manifest["model_sources"][args.model]
    snapshot_download(model["repo"], revision=model["revision"], local_dir=args.root/"tokenizers"/args.model,
                      allow_patterns=["config.json", "tokenizer*", "*.jinja", "chat_template*", "vocab.json",
                                      "merges.txt", "special_tokens_map.json", "added_tokens.json", "*.model"])
    for rel, meta in manifest["files"].items():
        path = Path(rel)
        if args.model not in path.parts:
            continue
        if path.parts[0] == "artifacts":
            hf_hub_download(manifest["artifact_repo"], "/".join(path.parts[1:]), repo_type="dataset",
                            revision=manifest["artifact_revision"], local_dir=args.root/"artifacts")
        else:
            hf_hub_download(model["repo"], path.name, revision=model["revision"], local_dir=args.root/path.parent)
        verify(args.root/path, meta)
    benches = args.root/"benchmarks"
    benches.mkdir(exist_ok=True, parents=True)
    for name, meta in manifest["benchmarks"].items():
        path = benches/name
        if not path.exists():
            with tempfile.NamedTemporaryFile(dir=benches, delete=False) as tmp:
                temporary = Path(tmp.name)
                try:
                    with urlopen(meta["url"], timeout=60, context=ssl.create_default_context(cafile=certifi.where())) as src:
                        for block in iter(lambda: src.read(1024*1024), b""):
                            tmp.write(block)
                    tmp.flush()
                    verify(temporary, meta)
                    temporary.replace(path)
                finally:
                    temporary.unlink(missing_ok=True)
        verify(path, meta)


if __name__ == "__main__":
    main()
