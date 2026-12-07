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
| `setup/setup_venv.sh` | creates `.venv` (Python 3.10) with the pinned simulator stack, via uv |
| `setup/get_libero.sh` | clones LIBERO at the tested commit into `third_party/` |
| `jobs/smoke_test.sbatch` | the smoke test as a Slurm job on a beehive GPU node |
| `jobs/lib.sh` | shared job setup: per-job node-local scratch folder, deleted when the job ends (also on time-limit kills) |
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
   cd ~/shortcut_learning_generative_classifier && bash setup/setup_venv.sh && bash setup/get_libero.sh
   ```
   ```bash
   .venv/bin/python scripts/download_libero.py --tasks 1 2 6 9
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
- **Importing LIBERO.** `pip install -e .` on LIBERO does not give an importable package. We put the clone on
  `sys.path` instead.
- **Interactive prompt.** LIBERO prompts on stdin for a config path at first import. `ensure_libero_importable()`
  writes the config first.
- **Re-rendering stored demos** needs two corrections; see the module docstring in `src/slgc/libero_scene.py`:
  - copy each demo's cabinet and stove poses from its stored XML
  - stored image $t$ corresponds to stored state $t+1$
