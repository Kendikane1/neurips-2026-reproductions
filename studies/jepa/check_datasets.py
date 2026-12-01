"""Verify torchvision archive checksums, per-file integrity and split sizes without loading STL-10 into RAM."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import tempfile

from torchvision.datasets import CIFAR10, CIFAR100, STL10
from torchvision.datasets.utils import check_integrity


def fingerprint(path, expected):
    md5 = hashlib.md5()
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            md5.update(chunk)
            sha.update(chunk)
    if md5.hexdigest() != expected:
        raise ValueError(f"Unexpected archive: {path}")
    return sha.hexdigest()


def ensure_files(root, cls, checks):
    folder = root / cls.base_folder
    missing = {}
    for name, md5 in checks:
        path = folder / name
        if path.exists():
            if not check_integrity(str(path), md5):
                raise ValueError(f"Unexpected extracted file: {path}")
        else:
            missing[f"{cls.base_folder}/{name}"] = md5
    if missing:
        folder.mkdir(exist_ok=True)
        with tarfile.open(root / cls.filename) as archive:
            for member in archive:
                name = Path(member.name).as_posix()
                if name not in missing or not member.isfile():
                    continue
                path = root / name
                digest = hashlib.md5()
                expected = missing.pop(name)
                with tempfile.NamedTemporaryFile(dir=folder) as out, archive.extractfile(member) as src:
                    for chunk in iter(lambda: src.read(4 * 1024 * 1024), b""):
                        digest.update(chunk)
                        out.write(chunk)
                    if expected is not None and digest.hexdigest() != expected:
                        raise ValueError(f"Unexpected archive member: {path}")
                    out.flush()
                    path.hardlink_to(out.name)
        if missing:
            raise ValueError(f"Missing archive members: {list(missing)}")


def check_dataset(root, cls):
    archive_hash = fingerprint(root / cls.filename, cls.tgz_md5)
    files = list(cls.train_list) + list(cls.test_list)
    if cls in (CIFAR10, CIFAR100):
        files.append((cls.meta["filename"], cls.meta["md5"]))
    if cls == STL10:
        files.extend([(cls.class_names_file, None), (cls.folds_list_file, None)])
    ensure_files(root, cls, files)
    if cls == STL10:
        # Torchvision loads 2.9 GB for train+unlabeled; inspect the same image records in place.
        counts = {}
        for split, expected in (("train", 5000), ("unlabeled", 100000), ("test", 8000)):
            extent = (root / cls.base_folder / f"{split}_X.bin").stat().st_size
            count, remainder = divmod(extent, 3 * 96 * 96)
            if remainder or count != expected:
                raise ValueError(f"Unexpected STL-10 {split} layout")
            counts[split] = count
    else:
        counts = {split: len(cls(root=str(root), train=split == "train", download=False))
                  for split in ("train", "test")}
        if counts != {"train": 50000, "test": 10000}:
            raise ValueError(f"Unexpected split counts: {counts}")
    return {"archive": cls.filename, "torchvision_md5": cls.tgz_md5, "archive_sha256": archive_hash,
            "verified_member_files": len(files), "images": counts}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("dataset", choices=["cifar10", "cifar100", "stl10"])
    args = parser.parse_args()
    cls = {"cifar10": CIFAR10, "cifar100": CIFAR100, "stl10": STL10}[args.dataset]
    print(json.dumps(check_dataset(args.root.resolve(), cls), indent=2))
