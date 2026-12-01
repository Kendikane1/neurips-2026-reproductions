#!/bin/bash -l
#SBATCH --job-name=jepa-c10-s0
#SBATCH --partition=hardwarelab-gpu
#SBATCH --nodelist=gn004
#SBATCH --gres=gpu:1
#SBATCH --time=05:30:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=logs/cifar10-%j.out
#SBATCH --error=logs/cifar10-%j.err
#SBATCH --mail-type=ALL

set -euo pipefail
umask 077
root="$PWD"
revision=3176215b2d1613fd56d7b7eb99f8126aad9bc9cb
module load python/3.12.4 cuda/12.5
export PATH="$root/env/bin:$PATH" PYTHONNOUSERSITE=1 OMP_NUM_THREADS=2
unset EPOCHS LAUNCH
export DATA_DIR="$root/data" OUT_DIR="$root/runs/cifar10-$SLURM_JOB_ID"
mkdir "$OUT_DIR"
[[ $(git -C "$root/source" rev-parse HEAD) == "$revision" ]]
git -C "$root/source" diff --quiet "$revision" -- image
(cd "$DATA_DIR" && printf '%s  cifar-10-python.tar.gz\n' c58f30108f718f92721af3b95e74349a | md5sum -c)
python - <<'PY'
import torch
from torchvision.datasets import CIFAR10
import os
if not torch.cuda.is_available() or "H100" not in torch.cuda.get_device_name() or not torch.cuda.is_bf16_supported():
    raise RuntimeError("Expected BF16-capable H100")
for train, size in [(True, 50000), (False, 10000)]:
    if len(CIFAR10(os.environ["DATA_DIR"], train=train, download=False)) != size:
        raise ValueError("Incomplete CIFAR-10")
print(torch.__version__, torch.cuda.get_device_name(), flush=True)
PY
cd "$root/source/image"
python -m pip list --format=freeze > "$OUT_DIR/packages.txt"
bash scripts/run.sh cifar10 --cell 0 --show > "$OUT_DIR/command.txt"
bash scripts/run.sh cifar10 --cell 0
python - <<'PY'
import hashlib, json, math, os
from pathlib import Path
root = Path(os.environ["OUT_DIR"])
tag = "cifar10_standard_d4_seed0"
folder = root / "cifar10" / tag
metrics = folder / (tag + "_metrics.json")
record = json.loads(metrics.read_bytes())
config = record["config"]
for name, value in dict(dataset="cifar10", predictor_type="standard", pred_depth=4, effective_pred_depth=4,
                        model_name="vit_small", patch_size=4, crop_size=32, enc_mask_scale=[0.8, 0.9]).items():
    if config[name] != value:
        raise ValueError(f"Unexpected {name}: {config[name]}")
probe = record["probe_acc"]["epoch_100"]
if not all(math.isfinite(probe[k]) and 0 <= probe[k] <= 1 for k in ["train_acc", "test_acc"]):
    raise ValueError(f"Invalid endpoint: {probe}")
path = folder / (tag + "-latest.pth.tar")
import torch
checkpoint = torch.load(path, map_location="cpu", mmap=True, weights_only=False)
if checkpoint["epoch"] != 100 or not checkpoint["target_encoder"]:
    raise ValueError("Incomplete final EMA checkpoint")
with path.open("rb") as f:
    digest = hashlib.file_digest(f, "sha256").hexdigest()
receipt = dict(scope="one CIFAR-10 standard seed", seed=0, epoch=100, probe=probe,
               metrics_sha256=hashlib.sha256(metrics.read_bytes()).hexdigest(), checkpoint_sha256=digest)
(root / "endpoint.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY
