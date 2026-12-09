#!/usr/bin/env bash
#SBATCH --job-name=slgc-h1
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --array=0-7
#SBATCH --output=slurm-%x-%A_%a.out
# Planner sweep. Default: the H1 sanity check at rho = 1 (no counterexamples): does the discriminative planner follow
# the viewpoint cue on conflict scenes? Task pairs 2+3 and 2+9; distance between the two viewpoint ranges d = 10, 20, 40, 70 deg (centres
# 45 -+ d/2, radius 5, task 2 in the lower range); n = 40 demos per task; seeds 0-2.
# Each array task renders one dataset on the GPU (EGL) into node-local scratch, then trains the three seeds.
#
# Submit from the repo root (task 3's demo file must be downloaded first; README, "On beehive"):
#   sbatch jobs/h1_sweep.sbatch
# The training grid can be widened with environment variables (space-separated lists), e.g. counterexamples and
# input resolutions:
#   MS="0 1 2 4" SIZES="48 64 84" sbatch jobs/h1_sweep.sbatch
# Results: outputs/h1_sweep/<dataset>/disc_px<size>_n<n>_m<m>_seed<s>/results.json. Summary table:
#   python3 scripts/summarize_results.py outputs/h1_sweep
# The datasets themselves can be changed too: PAIRS (as A+B), DISTANCES and SPREADS (bowl spread radius s in cm,
# 0 = LIBERO's positions). The array index runs over pair x distance x spread, so --array must match the grid size
# (the job stops with an error otherwise). Bowl-spread sweep, pair 2+9, 3 distances x 2 spreads = 6 tasks:
#   PAIRS="2+9" DISTANCES="20 40 70" SPREADS="2 4" MS="0 1 2 4" SIZES="48 64 84" OUT_ROOT=outputs/spread_sweep \
#       sbatch --array=0-5 jobs/h1_sweep.sbatch
# PLANNER=gen trains the generative planner (scripts/train_gen_planner.py) instead of the discriminative one; its runs
# take much longer, so give the job more time (gpu partition: up to 8 h), e.g. a validation-only pilot:
#   PLANNER=gen PAIRS="2+9" DISTANCES="40" SPREADS="4" MS="1" SEEDS="0" \
#       TRAIN_ARGS="--steps 30000 --no-test --amp fp16 --precision-check --save-model" \
#       OUT_ROOT=outputs/gen_pilot sbatch --array=0-0 --time=07:00:00 jobs/h1_sweep.sbatch
# (On a 2080 Ti, training runs at about 0.4 s per step: 30k steps take about 3.4 h before scoring.)
# Generative grid (defaults: 4000 steps, fp16): one submission per m, so each array task trains 3 seeds of one
# (d, m) and stays well inside the time limit (2080 Ti: about 1.1-1.5 h per run; Blackwell: about 20-25 min):
#   for m in 0 1 2 4; do PLANNER=gen PAIRS="2+9" DISTANCES="20 40 70" SPREADS="4" MS="$m" SEEDS="0 1 2" \
#       TRAIN_ARGS="--steps 4000 --amp fp16 --save-model" OUT_ROOT=outputs/gen_grid \
#       sbatch --array=0-2 --time=06:00:00 jobs/h1_sweep.sbatch; done
# Renderer (Dec 9): every dataset rendered on a 2080 Ti differs from the same dataset rendered on six newer GPU models,
# which all agree with each other bit for bit (check: jobs/render_check.sbatch). Render everything that will be
# compared on the same side of that line. The generative grid used the newer GPUs, so its reruns add
# --exclude=g10,g12,g13 (the 2080 Ti nodes).
# For a quick test of this script (e.g. on CPU), extra arguments can be passed to the two scripts and the output moved:
#   BUILD_ARGS="--test-scenes 3" TRAIN_ARGS="--steps 100" OUT_ROOT=/tmp/test SLURM_ARRAY_TASK_ID=4 bash jobs/h1_sweep.sbatch
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-$(pwd)}"
source jobs/lib.sh

PAIRS=(${PAIRS:-2+3 2+9})
DISTANCES=(${DISTANCES:-10 20 40 70})
SPREADS=(${SPREADS:-0})  # bowl spread radius (cm)
SEEDS=(${SEEDS:-0 1 2})
NS=(${NS:-40})        # training demos per task
MS=(${MS:-0})         # of which counterexamples
SIZES=(${SIZES:-84})  # planner input resolution
PLANNER=${PLANNER:-disc}
case "$PLANNER" in
    disc) TRAIN_SCRIPT=scripts/train_planner.py ;;
    gen) TRAIN_SCRIPT=scripts/train_gen_planner.py ;;
    *) echo "PLANNER must be disc or gen, not $PLANNER"; exit 1 ;;
esac
i=${SLURM_ARRAY_TASK_ID:-0}
NP=${#PAIRS[@]}; ND=${#DISTANCES[@]}; NSP=${#SPREADS[@]}
if [ "$i" -ge $((NP * ND * NSP)) ]; then
    echo "array task $i is outside the grid of $NP pairs x $ND distances x $NSP spreads (use --array=0-$((NP * ND * NSP - 1)))"
    exit 1
fi
read -r A B <<< "${PAIRS[$((i / (ND * NSP)))]/+/ }"
D=${DISTANCES[$(((i / NSP) % ND))]}
S=${SPREADS[$((i % NSP))]}
CA=$((45 - D / 2))
CB=$((45 + D / 2))
NAME=$(python -c "import sys; sys.path.insert(0, 'src'); from slgc.planner_data import dataset_dirname; print(dataset_dirname(($A, $B), ($CA, $CB), 5, $S))")
OUT="${OUT_ROOT:-outputs/h1_sweep}/$NAME"
echo "array task $i: pair $A+$B, d=$D (task $A: $((CA - 5))-$((CA + 5)) deg, task $B: $((CB - 5))-$((CB + 5)) deg)," \
     "bowl spread $S cm, planner $PLANNER -> $OUT"
mkdir -p "$OUT"

# Render (reads only the first state of each demo, so the LIBERO files are read in place, not staged).
python scripts/build_planner_data.py --pair "$A" "$B" --centres "$CA" "$CB" --radius 5 --spread "$S" \
    --seeds "${SEEDS[@]}" --out-root "$JOB_SCRATCH/planner_data" ${BUILD_ARGS:-}
DATA="$JOB_SCRATCH/planner_data/$NAME"
# Several jobs can finish rendering the same dataset at the same moment (e.g. one submission per m), and a plain cp
# then fails with "File exists" and stops the job (Dec 9: 5 of 24 grid tasks). Write the copy under a unique name and
# rename it into place (atomic). Each job renders its own copy, so this file is the last writer's; the hashes of the
# images a run actually used are in its results.json.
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
python scripts/show_planner_data.py --data "$DATA" --seed "${SEEDS[0]}" --n "${NS[-1]}" --m "${MS[-1]}" \
    --input-size "${SIZES[0]}" --out "$OUT/sheet.png" || echo "WARNING: contact sheet failed (results are unaffected)"
