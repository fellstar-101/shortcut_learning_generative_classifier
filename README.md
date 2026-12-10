# Shortcut learning: generative vs. discriminative planners in robot manipulation

A class project. Can a **generative classifier** (Li, Kumar & Pathak, ICLR 2025) avoid the viewpoint shortcut that
Xing et al. (CoRL 2025) documented in robot policies trained on LIBERO-Spatial?

- A **planner** looks at the first camera frame and decides which task to do.
- A learned **mover** (a Diffusion Policy given that decision) carries it out.
- In training, the camera angle (or table colour) is correlated with the task. The correlation is broken at test time.

Work in progress.

## Layout

| Path | What |
|---|---|
| `src/slgc/libero_scene.py` | LIBERO setup, demo loading, re-rendering with camera azimuth / table colour / distractor-bowl controls |
| `scripts/download_libero.py` | downloads LIBERO-Spatial demo files from Hugging Face |
| `scripts/smoke_test.py` | checks the simulator stack on a new machine |
| `scripts/viewpoint_survey.py` | renders candidate tasks across camera azimuths; bowl visibility and image position, gripper in frame |
| `scripts/show_viewpoint_levels.py` | ID and conflict first frames for a task pair under candidate viewpoint ranges |
| `src/slgc/planner_data.py` | planner datasets: demo splits, viewpoint sampling, first-frame rendering, counterexample selection |
| `src/slgc/planner_common.py` | shared by both planners: data loading, image preparation, metrics, model selection |
| `src/slgc/models.py` | planner networks (ResNet-18 with GroupNorm, from scratch) |
| `src/slgc/diffusion.py` | generative planner: class-conditional diffusion UNet, classification by denoising error |
| `scripts/build_planner_data.py` | renders a planner dataset for one task pair and viewpoint configuration |
| `scripts/train_planner.py` | trains and evaluates the discriminative planner on one configuration (n, m, seed) |
| `scripts/train_gen_planner.py` | the same for the generative planner (same data, inputs and checkpoint selection) |
| `scripts/show_planner_data.py` | contact sheet of a dataset's training and test images, as the planners see them |
| `scripts/summarize_results.py` | table of test metrics over seeds, one row per configuration (standard library only) |
| `setup/setup_venv.sh` | creates `.venv` (Python 3.10) with the pinned simulator stack, via uv |
| `setup/get_libero.sh` | clones LIBERO at the tested commit into `third_party/` |
| `jobs/smoke_test.sbatch` | the smoke test as a Slurm job on a beehive GPU node |
| `jobs/h1_sweep.sbatch` | Planner sweep as a Slurm array job: by default the H1 check over two task pairs and four viewpoint distances; pairs, distances, bowl spreads, counterexamples and resolutions can be changed |
| `jobs/table_sweep.sbatch` | Planner sweep with the table-colour cue (camera azimuth a shared nuisance): by default the discriminative level search over three azimuth widths, n = 200 units, m = 5, 10, 20, 100 |
| `jobs/lib.sh` | shared job setup: per-job node-local scratch folder, deleted when the job ends (also on time-limit kills) |
| `requirements-sim.txt` | simulator stack, pinned to versions tested together |
| `requirements-train.txt` | PyTorch, installed into the same venv (`setup_venv.sh --train`) |

## Setup

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/). No conda needed.

```bash
bash setup/setup_venv.sh        # creates .venv with requirements-sim.txt; add --train for PyTorch
bash setup/get_libero.sh        # clones LIBERO at the tested commit into third_party/
source .venv/bin/activate
python scripts/smoke_test.py    # downloads task 1 (0.5 GB) if missing; expect "SMOKE TEST PASSED"
```

On a machine without a GPU, render on CPU with `MUJOCO_GL=osmesa python scripts/smoke_test.py`.

### On beehive (TTIC)

Code, venv and data live in home. Jobs copy their data to a per-job folder on node-local `/scratch/$USER` and delete
it when they end (`jobs/lib.sh`).

Software is installed and data downloaded inside a CPU job, because the cluster docs say not to install on the
login node; compute nodes have internet. `git clone` and `sbatch` are fine on the login node.

1. On the login node, clone the repo. If the repo is private, first give the cluster a read-only deploy key
   (once; see "Private repo access" below) and clone with
   `git clone git@github-slgc:fellstar-101/shortcut_learning_generative_classifier.git ~/shortcut_learning_generative_classifier`.
   If it's public:
   ```bash
   git clone https://github.com/fellstar-101/shortcut_learning_generative_classifier.git ~/shortcut_learning_generative_classifier
   ```
   Then start a CPU job:
   ```bash
   srun -p cpu --cpus-per-task=4 --time=01:00:00 --pty bash
   ```
2. Inside that job, install uv if `command -v uv` prints nothing:
   ```bash
   curl -LsSf https://astral.sh/uv/install.sh | sh
   ```
   ```bash
   source $HOME/.local/bin/env
   ```
3. Still inside the job, set up and download (about 2.4 GB), then `exit`:
   ```bash
   cd ~/shortcut_learning_generative_classifier && bash setup/setup_venv.sh --train && bash setup/get_libero.sh
   ```
   ```bash
   .venv/bin/python scripts/download_libero.py --tasks 1 2 3 9
   ```
4. Back on the login node, submit the smoke test. Check on it with `squeue -u $USER`; its log is
   `slurm-slgc-smoke-<jobid>.out` in the repo folder.
   ```bash
   cd ~/shortcut_learning_generative_classifier && sbatch jobs/smoke_test.sbatch
   ```
5. `dev-gpu` is a single node, so after it passes, repeat on a regular GPU node, and on a Blackwell node (g0, g7, g11):
   ```bash
   sbatch --partition=gpu jobs/smoke_test.sbatch
   ```
   ```bash
   sbatch --partition=gpu --constraint=blackwell jobs/smoke_test.sbatch
   ```
   Check the constraint name in the cluster docs.

#### Planner experiments

A planner dataset is one task pair with one viewpoint range per task. Its training set is n demos per task, m of them
counterexamples rendered from the other task's range (rho = 1 - m/n). Optionally (`--spread S`), each scene's bowl is
moved from LIBERO's position by up to S cm (uniform in a disc; nothing else moves). See the docstring of
`src/slgc/planner_data.py` for the splits and file layout.

```bash
python scripts/build_planner_data.py --pair 2 9 --centres 35 55 --radius 5 --seeds 0 1 2
```
```bash
python scripts/train_planner.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 0 --out outputs/runs/pair2-9_c35-55_r5/disc_n40_m0_seed0
```
```bash
python scripts/train_gen_planner.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 0 --out outputs/runs/pair2-9_c35-55_r5/gen_n40_m0_seed0
```
```bash
python scripts/summarize_results.py outputs/runs
```

The generative planner needs a GPU in practice: it scores every image under both labels with N noise samples
(default 100). `--no-test` keeps test images out entirely, for hyperparameter pilots that may look only at
validation data drawn like the training data.

Training and evaluation images must be rendered on beehive GPUs. Images rendered on CPU (`MUJOCO_GL=osmesa`) differ
by about 1/255 per pixel; the training script and the summary mark such results "development-only".

On beehive, the H1 check runs as one array job: 8 tasks (two pairs x four viewpoint distances), each rendering its
dataset on the GPU into node-local scratch and training three seeds:

```bash
sbatch jobs/h1_sweep.sbatch
```
```bash
python3 scripts/summarize_results.py outputs/h1_sweep
```

The default grid is rho = 1 at 84 px. Environment variables widen it (space-separated lists; see the job file):
`MS="0 1 2 4" SIZES="48 64 84" sbatch jobs/h1_sweep.sbatch`. `PAIRS`, `DISTANCES` and `SPREADS` change the datasets;
the array then has to match the grid (pairs x distances x spreads). `PLANNER=gen` runs the generative planner
instead (give the job more time with `--time`; see the job file). The bowl-spread sweep (pair 2+9, 3 distances x
2 spreads):

```bash
PAIRS="2+9" DISTANCES="20 40 70" SPREADS="2 4" MS="0 1 2 4" SIZES="48 64 84" OUT_ROOT=outputs/spread_sweep sbatch --array=0-5 jobs/h1_sweep.sbatch
```

Table-colour cue (Dec 10): the table is orange in task A's scenes and blue in task B's, except m counterexample units
per task; the camera azimuth is uniform over a range of width w shared by both tasks. The discriminative level search
(three widths, one array task each; nodes excluded as in "Nodes to avoid" below; the job refuses to run on a 2080 Ti):

```bash
sbatch --exclude=g6,g10,g11,g12,g13,g19 jobs/table_sweep.sbatch
```
```bash
python3 scripts/summarize_results.py outputs/table_sweep
```

#### Nodes to avoid (updated Dec 10)

Every submission currently uses `--exclude=g6,g10,g11,g12,g13,g19`. The job files exclude nothing themselves (only
`table_sweep.sbatch` stops on a 2080 Ti), so give the whole list with every `sbatch`.

| node | GPU | why | status |
|---|---|---|---|
| g10, g12, g13 | RTX 2080 Ti | renders differ from all newer GPUs by ±1/255 in a few pixels, and not reproducibly even among themselves (Dec 9 render check); both planners must see bit-identical images | never use for anything that renders (`table_sweep.sbatch` refuses them) |
| g6 | A6000 | node-local `/scratch` full, "No space left on device" (Dec 10, two tasks; not our files) | retry: `jobs/lib.sh` now stops in seconds with a clear message if scratch is full, so a retry costs little |
| g19 | A6000 | Slurm could not set up the job's private temp directory (`container_p_join: open failed for /mnt/scratch/slurm-jobtmp/g19/...`); the job is cancelled before the script runs and left "launch failed requeued held" (Dec 10, job 3097519) | retry after a quick test (below); report to the admins if it persists |
| g11 | Blackwell | same pattern as g19 in the same job (batch step failed, task requeued and held); the log was overwritten by the rerun, so the error text itself was not seen | as g19 |

Not yet seen in any render check: RTX 5000 Ada (if one of g3, g5, g16, g20 has it). Every run records the hashes of
the images it used (results.json), and the planner comparison checks that both planners saw identical images
(`scripts/compare_planners.py`, so far for the camera-range grid), so a mismatch would show there.

Quick test of a node before trusting it again (a GPU for a few seconds; fails at once if the node is still broken):

```bash
srun -p gpu -w g19 --gres=gpu:1 -t 2 bash -c 'hostname; df -h /scratch | tail -1'
```

#### Private repo access (deploy key)

A deploy key gives the cluster read-only access to this one repository and nothing else in your GitHub account.
On the login node:

```bash
ssh-keygen -t ed25519 -f ~/.ssh/slgc_deploy -N "" -C "beehive read-only deploy key"
```
```bash
cat ~/.ssh/slgc_deploy.pub
```

On GitHub, open the repo's Settings → Deploy keys → Add deploy key. Paste the printed line and leave "Allow write
access" unticked. Then, on the login node, tell ssh to use that key for an alias `github-slgc`:

```bash
cat >> ~/.ssh/config <<'CFG'
Host github-slgc
  HostName ssh.github.com
  Port 443
  User git
  IdentityFile ~/.ssh/slgc_deploy
  IdentitiesOnly yes
CFG
chmod 600 ~/.ssh/config
```
```bash
ssh -T git@github-slgc
```

The last command should say "You've successfully authenticated" (answer `yes` if it asks to trust the host). Port
443 is used because some networks block ssh's usual port 22. `-N ""` means the key has no passphrase, which is a
reasonable trade-off for a read-only key to one repository.

Notes:
- Use Python 3.10, not LIBERO's original 3.8. PyTorch builds for CUDA 12.8+, which the Blackwell nodes need, don't
  exist for 3.8.
- Don't install LIBERO's own `requirements.txt`: it pins torch 1.11 and won't run on the Blackwell nodes.
- This repo keeps its own LIBERO config in `.libero_config/`. It never reads or changes `~/.libero/config.yaml`.
- Jobs on the 8 h partitions get SIGTERM at the time limit and SIGKILL 30 s later. Long training must save
  checkpoints and resume.

## What is not in the repo, and why

Datasets, rendered images, checkpoints, virtual environments and the LIBERO clone are git-ignored. They are
recreated by the scripts above on the machine that uses them:

- **Size.** The data are gigabytes; GitHub rejects files over 100 MB.
- **Machine-specific.** Virtual environments contain compiled binaries for one machine.
- **Third-party data.** The LIBERO data come from their own Hugging Face repository; we don't redistribute them.

Small results (metrics tables, figures) are committed.

## Gotchas found during setup

- **MuJoCo version.** MuJoCo 3.x breaks robosuite 1.4.0, with an assertion in `get_joint_qpos_addr`. Use 2.3.7.
- **robosuite's log file.** robosuite 1.4.0 opens `/tmp/robosuite.log` when imported. On shared cluster nodes
  another user's file is often there, and the import fails with `PermissionError`. `setup/setup_venv.sh` switches
  file logging off in the installed `robosuite/macros.py`; a `macros_private.py` would not help.
- **Importing LIBERO.** `pip install -e .` on LIBERO does not give an importable package. We put the clone on
  `sys.path` instead.
- **Interactive prompt.** LIBERO prompts on stdin for a config path at first import. `ensure_libero_importable()`
  writes the config first.
- **Re-rendering stored demos** needs two corrections; see the module docstring in `src/slgc/libero_scene.py`:
  - copy each demo's cabinet and stove poses from its stored XML
  - stored image $t$ corresponds to stored state $t+1$
