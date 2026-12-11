#!/usr/bin/env bash
#SBATCH --job-name=slgc-table
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --array=0-2
#SBATCH --output=slurm-%x-%A_%a.out
# Table-colour sweep (src/slgc/planner_data.py, "Table-colour shortcut"). The spurious cue is the table's colour: task
# A's tables are orange and task B's blue, except m counterexample units per task, which get the other colour. The
# camera azimuth is a nuisance shared by both tasks, uniform over a range of width w centred at 45 deg. A unit is one
# draw of (azimuth, shade, bowl offset) from a pool demo; n = 200 units per task (40 pool demos x 5 draws).
# Each array task renders one dataset (one width and spread) on the GPU into node-local scratch, then trains every
# (input size, n, m, seed) on it.
#
# Default: the discriminative level search. Pair 2+9, bowl spread 4 cm, w = 10, 40, 70 deg, n = 200,
# m = 5, 10, 20 (rho = .975, .95, .9) and the balanced control m = 100, seeds 0-2, 84 px:
#   sbatch --exclude=g6,g10,g11,g12,g13,g19 jobs/table_sweep.sbatch   (nodes: README, "Nodes to avoid")
# Results: outputs/table_sweep/<dataset>/disc_px84_n200_m<m>_seed<s>/results.json. Summary table:
#   python3 scripts/summarize_results.py outputs/table_sweep
# Variables (space-separated lists): WIDTHS, SPREADS, SEEDS, NS, MS, SIZES; PAIR (as A+B); PLANNER (disc or gen);
# DRAWS (units per pool demo, default 5, so n <= 200; e.g. DRAWS=25 NS=1000 for n = 1000, folder suffix _d25);
# TEST_SEED (another seed draws a fresh test set: the dataset folder gets a _test<seed> suffix); OUT_ROOT;
# BUILD_ARGS and TRAIN_ARGS are passed to the build and training scripts. The array index runs over width x spread, so
# --array must match the grid size (the job stops with an error otherwise).
# Renderer: images rendered on a 2080 Ti differ from those of the newer GPUs, which agree bit for bit (Dec 9,
# jobs/render_check.sbatch). So that both planners always see identical images, this job refuses to run on a 2080 Ti
# (set ALLOW_2080TI=1 to override, e.g. for a test).
# For a quick test (e.g. on CPU), with a small dataset and short training:
#   BUILD_ARGS="--draws 2 --val-draws 2 --test-draws 2 --test-scenes 3" NS=80 MS=5 SEEDS=0 TRAIN_ARGS="--steps 50" \
#       OUT_ROOT=/tmp/test SLURM_ARRAY_TASK_ID=2 bash jobs/table_sweep.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source jobs/lib.sh

if nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qi "2080" && [ "${ALLOW_2080TI:-0}" != 1 ]; then
    echo "ERROR: this node has a 2080 Ti, whose renders differ from the newer GPUs'; resubmit with --exclude=$(hostname -s)"
    exit 1
fi

PAIR=${PAIR:-2+9}
WIDTHS=(${WIDTHS:-10 40 70})  # width w of the shared azimuth range (deg)
SPREADS=(${SPREADS:-4})       # bowl spread radius (cm)
SEEDS=(${SEEDS:-0 1 2})
NS=(${NS:-200})               # training units per task
MS=(${MS:-5 10 20 100})       # of which counterexamples
SIZES=(${SIZES:-84})          # planner input resolution
TEST_SEED=${TEST_SEED:-20000}
DRAWS=${DRAWS:-5}
PLANNER=${PLANNER:-disc}
case "$PLANNER" in
    disc) TRAIN_SCRIPT=scripts/train_planner.py ;;
    gen) TRAIN_SCRIPT=scripts/train_gen_planner.py ;;
    *) echo "PLANNER must be disc or gen, not $PLANNER"; exit 1 ;;
esac
i=${SLURM_ARRAY_TASK_ID:-0}
NW=${#WIDTHS[@]}; NSP=${#SPREADS[@]}
if [ "$i" -ge $((NW * NSP)) ]; then
    echo "array task $i is outside the grid of $NW widths x $NSP spreads (use --array=0-$((NW * NSP - 1)))"
    exit 1
fi
read -r A B <<< "${PAIR/+/ }"
W=${WIDTHS[$((i / NSP))]}
S=${SPREADS[$((i % NSP))]}
NAME=$(python -c "import sys; sys.path.insert(0, 'src'); from slgc.planner_data import table_dirname; print(table_dirname(($A, $B), $W, $S, $TEST_SEED, $DRAWS))")
OUT="${OUT_ROOT:-outputs/table_sweep}/$NAME"
echo "array task $i: pair $A+$B, table colour cue, shared azimuth range w=$W deg, bowl spread $S cm," \
     "$DRAWS units per pool demo, test seed $TEST_SEED, planner $PLANNER -> $OUT"
mkdir -p "$OUT"

python scripts/build_planner_data.py --shortcut table --pair "$A" "$B" --width "$W" --spread "$S" \
    --test-seed "$TEST_SEED" --draws "$DRAWS" --seeds "${SEEDS[@]}" --out-root "$JOB_SCRATCH/planner_data" ${BUILD_ARGS:-}
DATA="$JOB_SCRATCH/planner_data/$NAME"
# Atomic copy: jobs that render the same dataset may finish at the same moment (jobs/h1_sweep.sbatch, Dec 9).
cp "$DATA/manifest.json" "$OUT/.manifest.json.${SLURM_JOB_ID:-$$}"
mv -f "$OUT/.manifest.json.${SLURM_JOB_ID:-$$}" "$OUT/manifest.json"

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

# Contact sheet of the images as the planners see them (diagnostic only: never let it fail the job).
python scripts/show_planner_data.py --data "$DATA" --seed "${SEEDS[0]}" --n "${NS[-1]}" --m "${MS[0]}" \
    --input-size "${SIZES[0]}" --out "$OUT/sheet.png" || echo "WARNING: contact sheet failed (results are unaffected)"
