#!/usr/bin/env bash
#SBATCH --job-name=slgc-smoke
#SBATCH --partition=dev-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
# Smoke test on a GPU node: GPU (EGL) rendering, render/stored-image match, rendering speed.
# Submit from the repo root after setup (README, "On beehive"):  sbatch jobs/smoke_test.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source .venv/bin/activate
echo "host: $(hostname); GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo none)"

# Stage the task file to node-local disk (the cluster docs ask jobs not to do heavy I/O on home).
FILE=$(python -c 'import sys; sys.path.insert(0, "src"); from slgc.libero_scene import dataset_filename; print(dataset_filename(1))')
[ -f "data/libero/$FILE" ] || { echo "data/libero/$FILE missing: run scripts/download_libero.py --tasks 1 on the login node first"; exit 1; }
SCRATCH_DIR="${SCRATCH_DIR:-/scratch/$USER}"
mkdir -p "$SCRATCH_DIR/libero/$(dirname "$FILE")"
cp -u "data/libero/$FILE" "$SCRATCH_DIR/libero/$FILE"

python scripts/smoke_test.py --task 1 --data-dir "$SCRATCH_DIR/libero" --out outputs/smoke_test_beehive
