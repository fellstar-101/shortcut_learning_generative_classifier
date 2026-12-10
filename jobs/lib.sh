# Shared setup for Slurm job scripts. Source it from the repo root:  source jobs/lib.sh
#
# Sets JOB_SCRATCH to a per-job folder on node-local disk and deletes it when the job ends.
# /scratch is never cleaned automatically, and other jobs of ours may share the node, hence
# one folder per job. On a time limit Slurm sends SIGTERM, then SIGKILL 30 s later, and no
# later lines of the script run, so cleanup has to be a trap.
SCRATCH_ROOT="${SCRATCH_DIR:-/scratch/$USER}"
JOB_SCRATCH="$SCRATCH_ROOT/slgc-${SLURM_JOB_ID:-local-$$}"
# Node-local disk can be full (Dec 10: two tasks on g6, "No space left on device"; README, "Nodes to avoid"). Report the node and the free space first,
# and stop at once with a clear message rather than partway through rendering. A planner dataset needs about 0.3 GB.
_slgc_free_kb=$(df -Pk "$(dirname "$SCRATCH_ROOT")" 2>/dev/null | awk 'NR == 2 {print $4}' || true)
_slgc_free="unknown"; [ -n "$_slgc_free_kb" ] && _slgc_free="$((_slgc_free_kb / 1048576)) GB"
echo "job ${SLURM_JOB_ID:-local} on $(hostname -s); partition ${SLURM_JOB_PARTITION:-none};" \
     "GPU: $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo none);" \
     "scratch free: $_slgc_free"
if { [ -n "$_slgc_free_kb" ] && [ "$_slgc_free_kb" -lt 2097152 ]; } || ! mkdir -p "$JOB_SCRATCH"; then
    echo "ERROR: node-local scratch on $(hostname -s) is full or not writable ($(dirname "$SCRATCH_ROOT")); resubmit with --exclude=$(hostname -s)"
    exit 1
fi
_slgc_cleanup() { rm -rf "$JOB_SCRATCH"; }
trap _slgc_cleanup EXIT
trap 'exit 143' TERM INT   # turn SIGTERM into a normal exit, so the EXIT trap runs
source .venv/bin/activate
# Let PyTorch grow GPU memory segments instead of fragmenting fixed ones (the generative planner alternates batch-64
# training steps with large scoring passes).
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
