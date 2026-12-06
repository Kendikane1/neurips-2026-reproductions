#!/bin/bash -l
#SBATCH --job-name=quarot-full-s0
#SBATCH --partition=hardwarelab-gpu
#SBATCH --nodelist=gn004
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/table2-%j.out
#SBATCH --error=logs/table2-%j.err
#SBATCH --mail-type=ALL

set -euo pipefail
umask 077
root="$PWD"
release="$root/releases/table2-$1"
[[ $1 =~ ^[a-f0-9]{64}$ ]]
wheels_id=3f954b4c1df6ae841d49cdd2c6f9892c8d835a0686b33abc19bb6cb74f693277
wheels="$root/releases/wheels-$wheels_id"
run="$root/runs/table2-quarot-s0-$SLURM_JOB_ID"
mkdir "$run"
module load python/3.12.4 cuda/12.5
export PATH="$root/software/venv/bin:$PATH"
export HF_HOME="$root/inputs" HF_HUB_CACHE="$root/inputs/hub" HF_DATASETS_CACHE="$root/inputs/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONNOUSERSITE=1 TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2
(
    cd "$release"
    printf '%s  SHA256SUMS\n' "$1" | sha256sum -c --strict
    sha256sum -c --strict SHA256SUMS
    cd "$wheels"
    printf '%s  SHA256SUMS\n' "$wheels_id" | sha256sum -c --strict
    sha256sum -c --strict SHA256SUMS
) > "$run/input-checks.log"
# The compute-node site wrapper and Linux quota-tools accept different arguments.
# The manifest pins an unprivileged copy of COSMA's native x86-64 quota client.
LC_ALL=C "$release/quota-linux" -w -f /cosma/apps > "$run/quota.txt"
awk '$1 ~ /:\/apps$/ && $2 ~ /^[0-9]+$/ && $3 ~ /^[0-9]+$/ && $3-$2 >= 17*1024*1024 {enough=1} END {exit !enough}' "$run/quota.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run/device.csv"
mapfile -t names < <(cut -d ' ' -f 3- "$wheels/SHA256SUMS")
[[ ${#names[@]} == 2 ]]
python -m pip install --no-deps --no-index --no-cache-dir --target "$run/kernels" \
    "$wheels/${names[0]}" "$wheels/${names[1]}" > "$run/kernel-install.log" 2>&1
export PYTHONPATH="$run/kernels"
python -m pip freeze > "$run/packages.txt"
python "$release/full_scale.py" "$root/releases/v1/source" "$run" quarot 0
