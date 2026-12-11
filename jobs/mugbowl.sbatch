#!/usr/bin/env bash
#SBATCH --job-name=slgc-mugbowl
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%x-%A_%a.out
# Mug-vs-bowl setting (src/slgc/mugbowl.py): the planner tells a procedurally generated mug from a bowl by shape;
# the spurious cue is the table colour (orange with the mug, blue with the bowl, except m counterexample units per
# class). Two stages, one dataset:
#
# STAGE=data renders the dataset once, on the GPU, into $DATA_ROOT/<name> (default outputs/planner_data): the pool
#   files for SEEDS, val.npz and test.npz (files already there are kept, so more seeds can be added later), plus a
#   contact sheet. Meshes and textures go to node-local scratch. Every training job then reads these same files, so
#   both planners see byte-identical images (the procedural generation runs on the CPU, and CPUs of different nodes
#   are not guaranteed to round identically, so the dataset is not re-rendered per job as in table_sweep).
# STAGE=train trains PLANNER (disc or gen) for every (input size, n, m) on each seed in SEEDS. Submitted as an array
#   (--array=0-<k-1> for k seeds), each array task takes one seed; without --array, one job runs all seeds in turn.
#   Results: $OUT_ROOT/<name>/<planner>_px<px>_n<n>_m<m>_seed<s>/ (default OUT_ROOT=outputs/mugbowl).
#
# Example (nodes to exclude: README, "Nodes to avoid"):
#   STAGE=data SEEDS="0 3 4 5 6 7" N_TEST=200 TEST_SEED=30000 sbatch --time=02:00:00 --exclude=g6,g10,g11,g12,g13,g19 jobs/mugbowl.sbatch
#   STAGE=train PLANNER=disc SEEDS="3 4 5 6 7" N_TEST=200 TEST_SEED=30000 sbatch --time=01:00:00 --exclude=... jobs/mugbowl.sbatch
#   STAGE=train PLANNER=gen SEEDS="3 4 5 6 7" N_TEST=200 TEST_SEED=30000 sbatch --array=0-4 --exclude=... jobs/mugbowl.sbatch
# Summary table: python3 scripts/summarize_results.py outputs/mugbowl
# Variables (space-separated lists): STAGE (data or train), SEEDS, NS (default 200), MS (default "10 100"), SIZES
# (default 128), PLANNER (disc or gen), N_TEST (test units per class, default 50; a non-default value adds _t<N_TEST>
# to the dataset folder), TEST_SEED (default 20000; another seed draws a fresh test set, folder suffix _test<seed>),
# DISTRACTOR (default butter), DATA_ROOT, OUT_ROOT; BUILD_ARGS and TRAIN_ARGS are passed to the build and training
# scripts. The data stage refuses to run on a 2080 Ti, whose renders differ from the newer GPUs' (ALLOW_2080TI=1 to
# override, e.g. for a test).
# For a quick test on CPU (small dataset, short training):
#   MUJOCO_GL=osmesa STAGE=data SEEDS=0 NS=40 MS=4 N_TEST=20 BUILD_ARGS="--n-pool 40 --n-val 20" DATA_ROOT=/tmp/t \
#       bash jobs/mugbowl.sbatch
#   STAGE=train SEEDS=0 NS=40 MS=4 N_TEST=20 TRAIN_ARGS="--steps 50" DATA_ROOT=/tmp/t OUT_ROOT=/tmp/t/runs bash jobs/mugbowl.sbatch
# (Set the test set with N_TEST and TEST_SEED, not BUILD_ARGS: they also name the dataset folder.)
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source jobs/lib.sh

STAGE=${STAGE:?set STAGE=data or STAGE=train}
SEEDS=(${SEEDS:-0 1 2})
NS=(${NS:-200})
MS=(${MS:-10 100})
SIZES=(${SIZES:-128})
N_TEST=${N_TEST:-50}
TEST_SEED=${TEST_SEED:-20000}
DISTRACTOR=${DISTRACTOR:-butter}
PLANNER=${PLANNER:-disc}
DATA_ROOT=${DATA_ROOT:-outputs/planner_data}
OUT_ROOT=${OUT_ROOT:-outputs/mugbowl}
NAME=$(python -c "import sys; sys.path.insert(0, 'src'); from slgc.mugbowl import mugbowl_dirname; print(mugbowl_dirname('$DISTRACTOR', $N_TEST, $TEST_SEED))")
DATA="$DATA_ROOT/$NAME"
case " ${BUILD_ARGS:-} " in *" --n-test"*|*" --test-seed"*|*" --distractor"*|*" --out-root"*)
    echo "ERROR: set N_TEST, TEST_SEED, DISTRACTOR and DATA_ROOT as variables, not in BUILD_ARGS (they name the dataset folder)"
    exit 1 ;;
esac

case "$STAGE" in
data)
    if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi "2080" && [ "${ALLOW_2080TI:-0}" != 1 ]; then
        echo "ERROR: this node has a 2080 Ti, whose renders differ from the newer GPUs'; resubmit with --exclude=$(hostname -s)"
        exit 1
    fi
    echo "data: pool seeds ${SEEDS[*]}, $N_TEST test units per class, test seed $TEST_SEED, distractor $DISTRACTOR -> $DATA"
    python scripts/build_mugbowl_data.py --seeds "${SEEDS[@]}" --n-test "$N_TEST" --test-seed "$TEST_SEED" \
        --distractor "$DISTRACTOR" --out-root "$DATA_ROOT" --work-dir "$JOB_SCRATCH/work" ${BUILD_ARGS:-}
    # Contact sheet of the images as the planners see them (diagnostic only: never let it fail the job).
    python scripts/show_planner_data.py --data "$DATA" --seed "${SEEDS[0]}" --n "${NS[-1]}" --m "${MS[0]}" \
        --input-size "${SIZES[0]}" --out "$DATA/sheet_seed${SEEDS[0]}.png" \
        || echo "WARNING: contact sheet failed (the dataset is unaffected)"
    ;;
train)
    case "$PLANNER" in
        disc) TRAIN_SCRIPT=scripts/train_planner.py ;;
        gen) TRAIN_SCRIPT=scripts/train_gen_planner.py ;;
        *) echo "PLANNER must be disc or gen, not $PLANNER"; exit 1 ;;
    esac
    if [ -n "${SLURM_ARRAY_TASK_ID:-}" ]; then
        i=$SLURM_ARRAY_TASK_ID
        if [ "$i" -ge "${#SEEDS[@]}" ]; then
            echo "array task $i is outside the ${#SEEDS[@]} seeds (${SEEDS[*]}); use --array=0-$((${#SEEDS[@]} - 1))"
            exit 1
        fi
        SEEDS=("${SEEDS[$i]}")
    fi
    OUT="$OUT_ROOT/$NAME"
    echo "train: planner $PLANNER, seeds ${SEEDS[*]}, n ${NS[*]}, m ${MS[*]}, ${SIZES[*]} px, data $DATA -> $OUT"
    mkdir -p "$OUT"
    for px in "${SIZES[@]}"; do
        for n in "${NS[@]}"; do
            for m in "${MS[@]}"; do
                [ "$m" -le "$n" ] || continue
                for s in "${SEEDS[@]}"; do
                    python "$TRAIN_SCRIPT" --data "$DATA" --seed "$s" --n "$n" --m "$m" --input-size "$px" \
                        --out "$OUT/${PLANNER}_px${px}_n${n}_m${m}_seed$s" ${TRAIN_ARGS:-}
                done
            done
        done
    done
    ;;
*)
    echo "STAGE must be data or train, not $STAGE"; exit 1 ;;
esac
