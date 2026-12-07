#!/usr/bin/env bash
#SBATCH --job-name=slgc-smoke
#SBATCH --partition=dev-gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
# Smoke test on a GPU node: GPU (EGL) rendering, render/stored-image match, rendering speed.
# Submit from the repo root after setup (README, "On beehive"):
#   sbatch jobs/smoke_test.sbatch                       # dev-gpu (one node only)
#   sbatch --partition=gpu jobs/smoke_test.sbatch       # a regular GPU node
# Command-line options override the #SBATCH lines above.
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source jobs/lib.sh

# Stage the task file to node-local disk (the cluster docs ask jobs not to do heavy I/O on home).
FILE=$(python -c 'import sys; sys.path.insert(0, "src"); from slgc.libero_scene import dataset_filename; print(dataset_filename(1))')
[ -f "data/libero/$FILE" ] || { echo "data/libero/$FILE missing: run scripts/download_libero.py --tasks 1 first"; exit 1; }
mkdir -p "$JOB_SCRATCH/libero/$(dirname "$FILE")"
cp "data/libero/$FILE" "$JOB_SCRATCH/libero/$FILE"

python scripts/smoke_test.py --task 1 --data-dir "$JOB_SCRATCH/libero" --out "outputs/smoke_test/$(hostname)"
