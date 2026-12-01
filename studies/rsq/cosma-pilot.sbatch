#!/bin/bash -l
#SBATCH --job-name=rsqpair
#SBATCH --partition=hardwarelab-gpu
#SBATCH --nodelist=gn004
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --output=logs/rsq-%j.out
#SBATCH --error=logs/rsq-%j.err
#SBATCH --mail-type=ALL
## Optional dependency template: #SBATCH --dependency=afterok:<job-id>

set -euo pipefail
umask 077
module load python/3.12.4 cuda/12.5
# The CUDA module exports CC=nvcc. Torch uses CC as nvcc's -ccbin.
export CC=/usr/bin/gcc CXX=/usr/bin/g++
test -x "$CC"
test -x "$CXX"
root="$PWD"
release="$root/releases/v1"
venv="$root/software/venv"
run="$root/runs/rsq-$SLURM_JOB_ID"
mkdir "$run"
export PATH="$venv/bin:$PATH"
export HF_HOME="$root/inputs" HF_HUB_CACHE="$root/inputs/hub" HF_DATASETS_CACHE="$root/inputs/datasets"
export HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TOKENIZERS_PARALLELISM=false OMP_NUM_THREADS=2 MAX_JOBS=1
export TORCH_CUDA_ARCH_LIST=9.0 FAST_HADAMARD_TRANSFORM_FORCE_BUILD=TRUE
export TMPDIR
TMPDIR=$(mktemp -d "/tmp/rsq-${SLURM_JOB_ID}.XXXXXX")
export PYTHONNOUSERSITE=1
# Bound each output file to 512 MiB, including the author's progress logs.
ulimit -f 524288
nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv > "$run/device.csv"
{ "$CC" --version; "$CXX" --version; nvcc --version; } > "$run/compilers.txt"
python -m pip freeze > "$run/packages.txt"

# Supply the SHA-256 of a preverified two-wheel manifest to reuse a CPU build.
if (( $# == 0 )); then
    cp -R "$release/source/third-party/fast-hadamard-transform" "$TMPDIR/hadamard"
    cp -R "$release/source/third-party/quip-sharp/quiptools" "$TMPDIR/quiptools"
    packages=("$TMPDIR/hadamard" "$TMPDIR/quiptools")
elif (( $# == 1 )) && [[ $1 =~ ^[a-f0-9]{64}$ ]]; then
    wheels="$root/releases/wheels-$1"
    (
        cd "$wheels"
        printf '%s  SHA256SUMS\n' "$1" | sha256sum --check --strict
        sha256sum --check --strict SHA256SUMS
    ) > "$run/wheel-check.log"
    mapfile -t names < <(cut -d ' ' -f 3- "$wheels/SHA256SUMS")
    [[ ${#names[@]} == 2 && ${names[0]} == fast_hadamard_transform-*.whl && ${names[1]} == quiptools_cuda-*.whl ]]
    packages=("$wheels/${names[0]}" "$wheels/${names[1]}")
else
    echo "Expected an optional SHA-256 wheel manifest digest" >&2
    exit 2
fi
python -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation \
    --target "$run/kernels" "${packages[@]}" > "$run/build.log" 2>&1
export PYTHONPATH="$run/kernels"
python "$release/pilot.py" "$release/source" "$run/paired-$SLURM_JOB_ID" --execute
