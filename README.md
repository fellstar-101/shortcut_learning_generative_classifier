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
| `setup/get_libero.sh` | clones LIBERO at the tested commit into `third_party/` |
| `requirements-sim.txt` | simulator stack, pinned to versions tested together |

## Setup

Requires Python 3.10. With conda:

```bash
conda create -n slgc python=3.10 -y
conda activate slgc
pip install -r requirements-sim.txt
```

Or, without conda, using uv:

```bash
uv venv -p 3.10 .venv
source .venv/bin/activate
uv pip install -r requirements-sim.txt
```

Then fetch LIBERO and run the smoke test. The smoke test downloads one task file (0.5 GB) on first run:

```bash
bash setup/get_libero.sh
python scripts/smoke_test.py
```

On a machine without a GPU, use CPU rendering:

```bash
MUJOCO_GL=osmesa python scripts/smoke_test.py
```

It should end with `SMOKE TEST PASSED` and write `outputs/smoke_test/first_frames.png`.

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
