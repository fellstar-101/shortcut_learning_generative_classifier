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
| `setup/setup_venv.sh` | creates `.venv` (Python 3.10) with the pinned simulator stack, via uv |
| `setup/get_libero.sh` | clones LIBERO at the tested commit into `third_party/` |
| `jobs/smoke_test.sbatch` | the smoke test as a Slurm job on a beehive GPU node |
| `requirements-sim.txt` | simulator stack, pinned to versions tested together |

## Setup

Requires Python 3.10 and [uv](https://docs.astral.sh/uv/). No conda needed.

```bash
bash setup/setup_venv.sh        # creates .venv with requirements-sim.txt
bash setup/get_libero.sh        # clones LIBERO at the tested commit into third_party/
source .venv/bin/activate
python scripts/smoke_test.py    # downloads task 1 (0.5 GB) if missing; expect "SMOKE TEST PASSED"
```

On a machine without a GPU, render on CPU with `MUJOCO_GL=osmesa python scripts/smoke_test.py`.

### On beehive (TTIC)

Code, venv and data live in home. Jobs copy their data to node-local `/scratch/$USER` before heavy I/O.

On the login node:

```bash
git clone https://github.com/fellstar-101/shortcut_learning_generative_classifier.git ~/shortcut_learning_generative_classifier
cd ~/shortcut_learning_generative_classifier
bash setup/setup_venv.sh
bash setup/get_libero.sh
.venv/bin/python scripts/download_libero.py --tasks 1 2 6 9     # about 2.4 GB
sbatch jobs/smoke_test.sbatch
```

The job runs on `dev-gpu` with 1 GPU and writes `slurm-slgc-smoke-<jobid>.out` in the repo folder.

Notes:
- Use Python 3.10, not LIBERO's original 3.8. PyTorch builds for CUDA 12.8+, which the Blackwell nodes need, don't
  exist for 3.8.
- Don't install LIBERO's own `requirements.txt`: it pins torch 1.11 and won't run on the Blackwell nodes.
- This repo keeps its own LIBERO config in `.libero_config/`. It never reads or changes `~/.libero/config.yaml`.

## What is not in the repo, and why

Datasets, rendered images, checkpoints, virtual environments and the LIBERO clone are git-ignored. They are
recreated by the scripts above on the machine that uses them:

- **Size.** The data are gigabytes; GitHub rejects files over 100 MB.
- **Machine-specific.** Virtual environments contain compiled binaries for one machine.
- **Third-party data.** The LIBERO data come from their own Hugging Face repository; we don't redistribute them.

Small results (metrics tables, figures) are committed.

## Gotchas found during setup

- **MuJoCo version.** MuJoCo 3.x breaks robosuite 1.4.0, with an assertion in `get_joint_qpos_addr`. Use 2.3.7.
- **Importing LIBERO.** `pip install -e .` on LIBERO does not give an importable package. We put the clone on
  `sys.path` instead.
- **Interactive prompt.** LIBERO prompts on stdin for a config path at first import. `ensure_libero_importable()`
  writes the config first.
- **Re-rendering stored demos** needs two corrections; see the module docstring in `src/slgc/libero_scene.py`:
  - copy each demo's cabinet and stove poses from its stored XML
  - stored image $t$ corresponds to stored state $t+1$
