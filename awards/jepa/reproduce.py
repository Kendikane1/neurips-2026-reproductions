"""One entry point for offline scoring, data verification and complete paid Modal training."""

import argparse
import hashlib
import shutil
import subprocess
import tarfile
import tempfile
import urllib.request
import uuid
import zipfile
from pathlib import Path

from audit import ARMS, DATA, REV, ROOT, SEEDS, check, export, validate_command

SOURCE = "7f3fd0d0b94e8e1e678ac5dd2e19d50ac204b9eaf1b3c61e6d1d53df2e190276"


def sha(p):
    with p.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def unpack(t, dest):
    # Only the exact pinned tarballs reach this routine. Support early Python 3.11 too.
    for f in t.getmembers():
        check(
            (f.isdir() or f.isfile())
            and not Path(f.name).is_absolute()
            and ".." not in Path(f.name).parts,
            "Unexpected archive member",
        )
    if hasattr(tarfile, "data_filter"):
        t.extractall(dest, filter="data")
    else:
        t.extractall(dest)


def local_inputs(archives, stage):
    check(sha(ROOT / "source.tar") == SOURCE, "Author archive mismatch")
    with tarfile.open(ROOT / "source.tar") as t:
        check(t.pax_headers.get("comment") == REV, "Source commit mismatch")
        unpack(t, stage / "author")
    image = stage / "author/image"
    for ds, seeds in SEEDS.items():
        entry = DATA[ds]
        archive = archives / entry["archive"]
        if not archive.exists():
            base = (
                "https://ai.stanford.edu/~acoates/stl10/"
                if ds == "stl10"
                else "https://www.cs.toronto.edu/~kriz/"
            )
            archive = stage / entry["archive"]
            with (
                urllib.request.urlopen(base + archive.name, timeout=120) as src,
                archive.open("xb") as dst,
            ):
                shutil.copyfileobj(src, dst)
        check(sha(archive) == entry["archive_sha256"], ds + " archive mismatch")
        folder = stage / "data" / ds
        folder.mkdir(parents=True)
        with tarfile.open(archive) as t:
            unpack(t, folder)
        (folder / "verified").write_text(entry["archive_sha256"])
        import os
        import shlex

        env = dict(os.environ)
        for k in ("LAUNCH", "EPOCHS"):
            env.pop(k, None)
        for i, arm in enumerate(ARMS):
            for j, seed in enumerate(seeds):
                cell = str(i * len(seeds) + j)
                cmd = ["bash", "scripts/run.sh", ds, "--cell", cell, "--show"]
                flags = shlex.split(
                    subprocess.check_output(cmd, cwd=image, text=True, env=env)
                )
                validate_command(flags, ds, seed, arm)
        print("Verified", ds, len(seeds) * 2, "launches", flush=True)


def train(stage, out):
    import modal

    run_id = "jepa-" + uuid.uuid4().hex[:12]
    inputs = modal.Volume.from_name(run_id + "-data", create_if_missing=True)
    results = modal.Volume.from_name(run_id + "-runs", create_if_missing=True)
    print("Input and output volumes", run_id + "-data", run_id + "-runs", flush=True)
    (out / "volumes.txt").write_text(run_id + "-data\n" + run_id + "-runs\n")
    with inputs.batch_upload() as batch:
        for ds in SEEDS:
            batch.put_directory(stage / "data" / ds, "/" + ds)
    template = (ROOT / "engine.py").read_text()
    check(
        template.count("INPUT_VOLUME") == template.count("OUTPUT_VOLUME") == 1,
        "Volume template mismatch",
    )
    engine = template.replace("INPUT_VOLUME", run_id + "-data").replace(
        "OUTPUT_VOLUME", run_id + "-runs"
    )
    (out / "executed.py").write_text(engine)
    for name in ["dataset_inputs.json", "source.tar"]:
        shutil.copyfile(ROOT / name, out / name)
    with (out / "driver.log").open("x") as log:
        status = subprocess.run(
            ["modal", "run", "executed.py"],
            cwd=out,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    archive = out / "evidence.zip"
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for f in results.listdir("/", recursive=True):
            name = f.path.lstrip("/")
            if name.endswith((".csv", ".json", ".yaml", ".log", ".txt")):
                check(".." not in Path(name).parts, "Unsafe volume path")
                z.writestr(name, b"".join(results.read_file(f.path)))
    status.check_returncode()
    export(archive, out)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["audit", "preflight", "train"])
    ap.add_argument("--archives", type=Path, default=Path("archives"))
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "audit":
        check(
            sha(ROOT / "evidence.zip")
            == (ROOT / "evidence.sha256").read_text().split()[0],
            "Evidence hash mismatch",
        )
        export(ROOT / "evidence.zip", out)
        for f in ["pairs.csv", "curves.csv", "runs.csv", "results.json", "data.js"]:
            check((out / f).read_bytes() == (ROOT / f).read_bytes(), f + " changed")
    else:
        with tempfile.TemporaryDirectory() as stage:
            local_inputs(args.archives.resolve(), Path(stage))
            if args.mode == "preflight":
                return
            train(Path(stage), out)
    for name in [
        "index.html",
        "style.css",
        "app.js",
        "reproduce.py",
        "audit.py",
        "test_audit.py",
        "engine.py",
        "requirements.txt",
        "author_records.json",
        "dataset_inputs.json",
        "source.tar",
        "UPSTREAM-LICENSE",
    ]:
        shutil.copyfile(ROOT / name, out / name)
    if args.mode == "audit":
        shutil.copyfile(ROOT / "evidence.zip", out / "evidence.zip")
    (out / "evidence.sha256").write_text(sha(out / "evidence.zip") + "  evidence.zip\n")


if __name__ == "__main__":
    main()
