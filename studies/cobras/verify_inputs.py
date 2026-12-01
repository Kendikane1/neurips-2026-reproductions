"""Verify every staged model and judge file against the recorded receipt."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(models, receipt):
    byte_count = 0
    file_count = 0
    for repo, entry in receipt.items():
        snapshot = models / repo.rsplit("/", 1)[-1] / entry["revision"]
        for name, record in entry["files"].items():
            path = snapshot / name
            if path.stat().st_size != record["bytes"]:
                raise ValueError(f"Size mismatch for {repo}/{name}")
            digest = hashlib.sha256()
            with path.open("rb") as handle:
                while chunk := handle.read(8 * 1024 * 1024):
                    digest.update(chunk)
            if digest.hexdigest() != record["sha256"]:
                raise ValueError(f"SHA-256 mismatch for {repo}/{name}")
            byte_count += record["bytes"]
            file_count += 1
    return {"repositories": len(receipt), "files": file_count, "verified_bytes": byte_count}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", type=Path, help="Directory containing all three model folders")
    parser.add_argument("--download", action="store_true", help="Fetch missing files from the pinned Hub revisions first")
    args = parser.parse_args()
    receipt = json.loads(Path(__file__).with_name("model_files.json").read_text())
    if args.download:
        from huggingface_hub import snapshot_download

        for repo, entry in receipt.items():
            snapshot_download(
                repo, revision=entry["revision"], allow_patterns=list(entry["files"]),
                local_dir=args.models / repo.rsplit("/", 1)[-1] / entry["revision"],
                max_workers=2,
            )
    print(json.dumps(verify(args.models, receipt)))
