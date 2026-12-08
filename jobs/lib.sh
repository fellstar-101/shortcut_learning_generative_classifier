# Shared setup for Slurm job scripts. Source it from the repo root:  source jobs/lib.sh
#
# Sets JOB_SCRATCH to a per-job folder on node-local disk and deletes it when the job ends.
# /scratch is never cleaned automatically, and other jobs of ours may share the node, hence
# one folder per job. On a time limit Slurm sends SIGTERM, then SIGKILL 30 s later, and no
# later lines of the script run, so cleanup has to be a trap.
JOB_SCRATCH="${SCRATCH_DIR:-/scratch/$USER}/slgc-${SLURM_JOB_ID:-local-$$}"
mkdir -p "$JOB_SCRATCH"
_slgc_cleanup() { rm -rf "$JOB_SCRATCH"; }
trap _slgc_cleanup EXIT
trap 'exit 143' TERM INT   # turn SIGTERM into a normal exit, so the EXIT trap runs
source .venv/bin/activate
# Let PyTorch grow GPU memory segments instead of fragmenting fixed ones (the generative planner alternates batch-64
# training steps with large scoring passes).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
echo "job ${SLURM_JOB_ID:-local} on $(hostname); partition ${SLURM_JOB_PARTITION:-none};" \
     "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo none)"
