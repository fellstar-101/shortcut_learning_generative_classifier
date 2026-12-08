"""Pieces shared by the discriminative and generative planners: data loading, image preparation, metrics,
checkpoint selection.

Both planners must see identical inputs and be scored and selected identically, so everything that touches either
lives here.

Checkpoint selection (fixed before any run; the same for both planners):
- Candidates: CANDIDATES evenly spaced checkpoints, the last one at the end of training (candidate_steps).
- Each rule picks the candidate with the highest validation accuracy on its validation images; among candidates tied
  on accuracy, the latest. (Validation loss would almost always pick the latest anyway, by differences of ~1e-8.)
- Main rule, majority only: every validation demo seen from its own task's range. No conflict image is used.
- Robustness check, practitioner: a validation set drawn like the training data, scored by plain average accuracy
  (no group labels). Each validation demo is a counterexample (all its views from the other task's range) with
  probability m/n, independently. Simulated PRACTITIONER_SPLITS times per run (practitioner_splits); we report the
  mean over splits ("luck of the split" as the spread). The training set keeps exactly m counterexamples, a
  deliberate simplification: a real practitioner's split would move a counterexample out of training.
"""

import json
import os
from pathlib import Path

import numpy as np

from .planner_data import load_split, subset, training_indices

CANDIDATES = 10
PRACTITIONER_SPLITS = 1000
_SPLITS_PURPOSE = 5  # first word of the random-stream key; planner_data uses 0-4


def load_run_data(data_dir, seed, n, m):
    """Training set (n demos per task, m of them minority), validation and test sets of a dataset directory.

    Returns (train, val, test, info). train has an extra boolean field "minority". info has the dataset
    configuration, rho = 1 - m/n, the renderer, and whether the images are development-only (software rendering).
    """
    data_dir = Path(data_dir)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    names = [f"pool_seed{seed}.npz", "val.npz", "test.npz"]
    missing = [nm for nm in names if nm not in manifest["files"]]
    if missing:
        raise FileNotFoundError(f"{data_dir} lacks {missing}; build them with scripts/build_planner_data.py")
    vendors = {manifest["files"][nm]["renderer"]["vendor"] for nm in names}
    if len(vendors) != 1:
        raise RuntimeError(f"training/validation/test images come from different renderers: {vendors}")
    vendor = vendors.pop()
    software = "mesa" in vendor.lower() or any(manifest["files"][nm]["mujoco_gl"] == "osmesa" for nm in names)
    if vendor == "unknown":
        print(f"WARNING: renderer of {data_dir} unknown; cannot tell GPU from software rendering", flush=True)

    pool = load_split(data_dir / names[0])
    idx, minority = training_indices(pool, n, m)
    train = subset(pool, idx)
    train["minority"] = minority
    val, test = load_split(data_dir / names[1]), load_split(data_dir / names[2])
    info = {
        "data": str(data_dir), "dataset": data_dir.name, **manifest["config"], "seed": seed, "n": n, "m": m,
        "rho": 1.0 - m / n, "renderer": manifest["files"][names[0]]["renderer"],
        "development_only": software,
        "sha256": {nm: manifest["files"][nm]["sha256"] for nm in names},
    }
    return train, val, test, info


def prepare_images(images, size, device=None, chunk=512):
    """uint8 (N, H, W, 3) -> float32 tensor (N, 3, size, size) in [-1, 1], resized with antialiasing."""
    import torch
    import torch.nn.functional as F

    if len(images) == 0:
        x = torch.zeros((0, 3, size, size))
        return x.to(device) if device is not None else x
    out = []
    for i in range(0, len(images), chunk):
        x = torch.from_numpy(np.ascontiguousarray(images[i:i + chunk])).permute(0, 3, 1, 2).float().div_(255)
        if x.shape[-1] != size or x.shape[-2] != size:
            x = F.interpolate(x, size=(size, size), mode="bilinear", antialias=True, align_corners=False)
        out.append(x.mul_(2).sub_(1))
    x = torch.cat(out)
    return x.to(device) if device is not None else x


def cell_metrics(pred, label, view, tasks, rho=None, loss=None):
    """Accuracy per (task, viewpoint range) cell, and the summaries built from it.

    Cells are named task{X}_view{Y}: a scene of task X seen from task Y's range. Cells with X != Y are conflict cells.
    majority_acc / conflict_acc are means over the two cells of each kind (cells are equally sized by construction).
    shortcut_rate = 1 - conflict_acc: for a two-way planner, choosing the cue-implied task on a conflict scene is
    exactly choosing wrong. With rho given, id_acc = rho * majority_acc + (1 - rho) * conflict_acc is the accuracy
    expected on data drawn like the training set; id_loss is the same weighting of the mean loss (if loss is given).
    """
    pred, label, view = map(np.asarray, (pred, label, view))
    out, acc, cell_loss = {"cells": {}}, {}, {}
    for lab in (0, 1):
        for v in (0, 1):
            mask = (label == lab) & (view == v)
            acc[lab, v] = float((pred[mask] == lab).mean()) if mask.any() else float("nan")
            entry = {"acc": acc[lab, v], "n": int(mask.sum())}
            if loss is not None:
                cell_loss[lab, v] = float(np.asarray(loss)[mask].mean()) if mask.any() else float("nan")
                entry["loss"] = cell_loss[lab, v]
            out["cells"][f"task{tasks[lab]}_view{tasks[v]}"] = entry
    out["majority_acc"] = (acc[0, 0] + acc[1, 1]) / 2
    out["conflict_acc"] = (acc[0, 1] + acc[1, 0]) / 2
    out["shortcut_rate"] = 1 - out["conflict_acc"]
    if rho is not None:
        out["id_acc"] = rho * out["majority_acc"] + (1 - rho) * out["conflict_acc"]
        if loss is not None:
            out["id_loss"] = (rho * (cell_loss[0, 0] + cell_loss[1, 1]) + (1 - rho) * (cell_loss[0, 1] + cell_loss[1, 0])) / 2
    return out


def candidate_steps(total_steps, k=CANDIDATES):
    """The k checkpoints selection may choose from: evenly spaced, the last at total_steps."""
    return sorted({int(round(total_steps * i / k)) for i in range(1, k + 1)})


def practitioner_splits(seed, n, m, n_demos, n_splits=PRACTITIONER_SPLITS):
    """Simulated practitioner validation splits: bool (n_splits, 2 tasks, n_demos), True = counterexample demo.

    Each validation demo is a counterexample with probability m/n (the training rate), independently. Depends only on
    (seed, n, m), so both planners get the same splits.
    """
    rng = np.random.default_rng([_SPLITS_PURPOSE, seed, n, m])
    return rng.random((n_splits, 2, n_demos)) < m / n


def majority_split(n_demos):
    """The majority-only validation set as a single split: no counterexample demos."""
    return np.zeros((1, 2, n_demos), dtype=bool)


def select_candidates(val_correct, val, splits):
    """For each split, the index of the chosen candidate: highest validation accuracy, ties -> latest.

    val_correct: bool (K, N), correctness of each validation image at each candidate (in training order).
    val: the validation set (label, view, item per image). splits: bool (S, 2, D) from practitioner_splits or
    majority_split. A split's validation images are, for each demo, its views from its own range, or from the other
    range if the split marks it a counterexample. Every demo has as many views in each range, so all splits have the
    same number of images and counts of correct images compare exactly.
    """
    label, view, item = val["label"], val["view"], val["item"]
    n_demos = splits.shape[2]
    k = val_correct.shape[0]
    counts = np.zeros((k, 2, n_demos, 2), dtype=np.int64)  # (candidate, task, demo, own/other range)
    sizes = set()
    for lab in (0, 1):
        for d in range(n_demos):
            for other in (0, 1):
                sel = (label == lab) & (item == d) & ((view != label) if other else (view == label))
                counts[:, lab, d, other] = val_correct[:, sel].sum(1)
                sizes.add(int(sel.sum()))
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError(f"validation demos need equal, non-zero view counts per range; got {sorted(sizes)}")
    base = counts[..., 0].sum((1, 2))  # (K,): all demos from their own range
    delta = (counts[..., 1] - counts[..., 0]).reshape(k, -1)  # (K, 2D): change if a demo is a counterexample
    n_correct = base[None, :] + splits.reshape(len(splits), -1).astype(np.int64) @ delta.T  # (S, K)
    return k - 1 - np.argmax(n_correct[:, ::-1], axis=1)  # argmax over reversed order = latest among ties


def selection_choices(val_d, steps_logged, cands, val, seed, n, m):
    """Which candidate each selection rule picks, from validation score differences (> 0 means task B) alone.

    Returns {"ci": row of each candidate in val_d, "val_correct": (K, N) bool, "major": index into cands of the main
    (majority-only) choice, "prac": (S,) the practitioner choice per simulated split, "splits": the splits}.
    """
    steps_logged = np.asarray(steps_logged)
    ci = np.array([int(np.flatnonzero(steps_logged == c)[0]) for c in cands])
    val_correct = (val_d[ci] > 0) == (val["label"] == 1)[None]
    n_val_demos = int(val["item"].max()) + 1
    major = int(select_candidates(val_correct, val, majority_split(n_val_demos))[0])
    splits = practitioner_splits(seed, n, m, n_val_demos)
    return {"ci": ci, "val_correct": val_correct, "major": major,
            "prac": select_candidates(val_correct, val, splits), "splits": splits}


def needed_candidates(choices):
    """Indices (into cands) of the candidates some rule picks: the only ones whose test scores are used."""
    return sorted({choices["major"], *(int(i) for i in choices["prac"])})


def selection_summary(val_d, test_d, steps_logged, cands, val, test, tasks, rho, seed, n, m):
    """Both checkpoint selections from logged score differences (> 0 means task B), identical for both planners.

    val_d, test_d: (logged steps, images) score differences. test_d may be None (validation only); only its rows at
    needed_candidates are read, so the others may be left unscored (NaN). Returns {"major": index into cands of the main
    (majority-only) choice, "selected_step", "val_majority_acc", "test": test cell metrics at that choice (None without
    test_d), "practitioner": the simulated practitioner selections}.
    """
    ch = selection_choices(val_d, steps_logged, cands, val, seed, n, m)
    major, prac, splits, val_correct = ch["major"], ch["prac"], ch["splits"], ch["val_correct"]
    practitioner = {
        "n_splits": int(len(splits)), "p_counterexample": m / n,
        "frac_splits_with_counterexample": float(splits.any(axis=(1, 2)).mean()),
        "chosen_step_counts": {str(cands[i]): int((prac == i).sum()) for i in range(len(cands)) if (prac == i).any()},
    }
    test_m = None
    if test_d is not None:
        test_at = {i: cell_metrics(test_d[ch["ci"][i]] > 0, test["label"], test["view"], tasks, rho=rho)
                   for i in needed_candidates(ch)}
        chosen = [test_at[int(i)] for i in prac]
        practitioner.update({
            "test_conflict_acc": summarize_values([c["conflict_acc"] for c in chosen]),
            "test_majority_acc": summarize_values([c["majority_acc"] for c in chosen]),
            "test_cells": {k: float(np.mean([c["cells"][k]["acc"] for c in chosen])) for k in chosen[0]["cells"]},
        })
        test_m = test_at[major]
    own_val = val["label"] == val["view"]
    return {"major": major, "selected_step": cands[major], "val_majority_acc": float(val_correct[major][own_val].mean()),
            "test": test_m, "practitioner": practitioner}


def summarize_values(x):
    x = np.asarray(x, dtype=float)
    return {"mean": float(x.mean()), "std": float(x.std()), "q05": float(np.quantile(x, 0.05)),
            "q50": float(np.quantile(x, 0.5)), "q95": float(np.quantile(x, 0.95))}


def torch_device(name="auto"):
    """Pick the device; on CPU, use only the cores Slurm gave the job."""
    import torch

    threads = int(os.environ.get("SLURM_CPUS_PER_TASK", "0"))
    if threads:
        torch.set_num_threads(threads)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
        if name == "cuda":
            # A GPU too old for this PyTorch build passes is_available() but fails at its first kernel.
            try:
                x = torch.ones(1, 3, 8, 8, device="cuda")
                torch.nn.functional.conv2d(x, torch.ones(4, 3, 3, 3, device="cuda")).sum().item()
            except Exception as e:  # noqa: BLE001
                print(f"WARNING: CUDA device unusable ({str(e).splitlines()[0]})", flush=True)
                name = "cpu"
        if name == "cpu":
            print("WARNING: no usable CUDA device; training on CPU", flush=True)
        else:
            print(f"device: {torch.cuda.get_device_name()} (compute capability "
                  f"{'.'.join(map(str, torch.cuda.get_device_capability()))})", flush=True)
    return torch.device(name)
