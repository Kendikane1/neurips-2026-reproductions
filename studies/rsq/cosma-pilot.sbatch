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
python -m pip freeze > "$run/packages.txt"

# Compile the pinned extensions in temporary copies so the author checkout stays clean.
cp -R "$release/source/third-party/fast-hadamard-transform" "$TMPDIR/hadamard"
cp -R "$release/source/third-party/quip-sharp/quiptools" "$TMPDIR/quiptools"
python -m pip install --no-index --no-cache-dir --no-deps --no-build-isolation \
    --target "$run/kernels" "$TMPDIR/hadamard" "$TMPDIR/quiptools" > "$run/build.log" 2>&1
export PYTHONPATH="$run/kernels"
python "$release/pilot.py" "$release/source" "$run/paired-$SLURM_JOB_ID" --execute
