#!/usr/bin/env bash
#SBATCH --job-name=slgc-render
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=slurm-%x-%j.out
# Do two GPU types render the same images? Renders one planner dataset (pair 2+9, d = 40, bowl spread 4 cm; pool seed 0,
# validation, test) on the GPU the job gets, into outputs/render_check/<GPU name>/ (about 100 MB). Pick the GPU type
# with --gres (types: sinfo -p gpu -o "%G %N"). With COMPARE=1 it renders nothing and runs scripts/compare_renders.py
# on every render there: which runs' recorded images each reproduces, and how much the renders differ.
# Two renders and the comparison, from the repo root:
#   a=$(sbatch --parsable --gres=gpu:nvidia_geforce_rtx_2080_ti:1 jobs/render_check.sbatch)
#   b=$(sbatch --parsable --gres=gpu:nvidia_rtx_a6000:1 jobs/render_check.sbatch)
#   COMPARE=1 sbatch --dependency=afterok:$a:$b jobs/render_check.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source jobs/lib.sh
ROOT=outputs/render_check
if [ "${COMPARE:-0}" = 1 ]; then
    python scripts/compare_renders.py "$ROOT" \
        --recorded outputs/gen_grid outputs/spread_sweep outputs/gen_pilot outputs/gen_pilot_fine
    exit 0
fi
GPU=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n 1 | sed 's/^NVIDIA //; s/[^A-Za-z0-9]\{1,\}/_/g')
python scripts/build_planner_data.py --pair 2 9 --centres 25 65 --radius 5 --spread 4 --seeds 0 \
    --out-root "$JOB_SCRATCH/render"
mkdir -p "$ROOT/$GPU"
cp "$JOB_SCRATCH"/render/*/* "$ROOT/$GPU/"
echo "wrote $ROOT/$GPU"
