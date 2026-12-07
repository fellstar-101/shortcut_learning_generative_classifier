"""Pieces shared by the discriminative and generative planners: data loading, image preparation, metrics.

Both planners must see identical inputs and be scored identically, so everything that touches either lives here.
"""

import json
import os
from pathlib import Path

import numpy as np

from .planner_data import load_split, subset, training_indices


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


def selection_key(val_metrics):
    """Model selection on ID validation only: higher rho-weighted accuracy, then lower rho-weighted loss.

    At rho = 1 the conflict cells get weight 0, so no conflict data is used.
    """
    return (val_metrics["id_acc"], -val_metrics["id_loss"])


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
