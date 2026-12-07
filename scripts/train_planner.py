"""Train and evaluate the discriminative planner (ResNet-18 from scratch) on one dataset configuration.

The training set is n demos per task from the dataset's pool, m of them counterexamples rendered from the other
task's viewpoint range (rho = 1 - m/n); see src/slgc/planner_data.py.

Checkpoint selection follows src/slgc/planner_common.py: 10 candidate checkpoints fixed in advance (every 300 steps
by default, including the last); highest validation accuracy, ties -> latest.
- Main result: majority-only validation (no conflict image is used for any choice).
- Robustness check: a practitioner's validation set drawn like the training data, simulated over 1,000 splits.
Model outputs on all validation and test images are logged every --eval-every steps, so the selection can be
recomputed later. Test metrics are logged for diagnostics (effective-robustness plots), never used for selection.

Writes to --out: results.json (configuration, both selections, test metrics per cell, training history) and
logits.npz (logit differences z_B - z_A on every validation and test image at every logged step).

Example:
    python scripts/train_planner.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 0 \\
        --out outputs/runs/pair2-9_c35-55_r5/disc_px84_n40_m0_seed0
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.planner_common import (  # noqa: E402
    CANDIDATES, candidate_steps, cell_metrics, load_run_data, majority_split, practitioner_splits, prepare_images,
    select_candidates, summarize_values, torch_device,
)


def random_shift(x, pad, gen):
    """Shift each image by up to `pad` pixels in x and y (edge padding, then crop back), as in DrQ."""
    import torch
    import torch.nn.functional as F

    h, w = x.shape[-2:]
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    off = torch.randint(0, 2 * pad + 1, (len(x), 2), generator=gen).tolist()
    return torch.stack([xp[i, :, oy:oy + h, ox:ox + w] for i, (oy, ox) in enumerate(off)])


def logit_diff(model, x, batch=256):
    """z_B - z_A for each image, as a float32 numpy array (> 0 means task B)."""
    import torch

    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + batch]).float() for i in range(0, len(x), batch)])
    model.train()
    return (logits[:, 1] - logits[:, 0]).cpu().numpy()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset directory from build_planner_data.py")
    ap.add_argument("--seed", type=int, required=True, help="selects the pool file, demo order and model init")
    ap.add_argument("--n", type=int, required=True, help="training demos per task (max 40)")
    ap.add_argument("--m", type=int, default=0, help="of which counterexamples (rendered from the other range)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-size", type=int, default=84)
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--warmup", type=int, default=100, help="linear warm-up steps, then cosine decay to 0")
    ap.add_argument("--eval-every", type=int, default=100, help="logging interval (diagnostics)")
    ap.add_argument("--aug", choices=["none", "shift"], default="none", help="shift: random shifts up to 4 px")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-model", action="store_true",
                    help="also save the weights chosen by the main (majority-only) rule (45 MB)")
    args = ap.parse_args()

    import torch
    import torch.nn.functional as F

    from slgc.models import resnet18_gn

    t_start = time.time()
    device = torch_device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator().manual_seed(args.seed)
    order_rng = np.random.default_rng([args.seed, 1])

    train, val, test, info = load_run_data(args.data, args.seed, args.n, args.m)
    tasks, rho = info["pair"], info["rho"]
    if info["development_only"]:
        print(f"WARNING: software-rendered images ({info['renderer']['renderer']}): results are development-only",
              flush=True)
    xs = {k: prepare_images(d["images"], args.input_size, device) for k, d in
          (("train", train), ("val", val), ("test", test))}
    ys = {k: torch.as_tensor(d["label"], device=device) for k, d in (("train", train), ("val", val), ("test", test))}
    print(f"{info['dataset']} seed {args.seed}: n={args.n} m={args.m} rho={rho:.3f}; "
          f"{len(train['label'])} train / {len(val['label'])} val / {len(test['label'])} test images; "
          f"device {device}", flush=True)

    model = resnet18_gn(num_classes=2).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / args.steps))))

    cands = candidate_steps(args.steps, CANDIDATES)
    eval_steps = set(range(args.eval_every, args.steps + 1, args.eval_every)) | set(cands)
    own_val = val["label"] == val["view"]
    n_train, batches, history, logged = len(train["label"]), [], [], {"step": [], "val": [], "test": []}
    best_major = {"acc": -1.0}  # online copy of the majority-only choice, only for --save-model
    run_loss, run_correct, run_seen = 0.0, 0, 0
    for step in range(1, args.steps + 1):
        if len(batches) < args.batch:  # sample without replacement within an epoch
            batches.extend(order_rng.permutation(n_train).tolist())
        idx = torch.as_tensor(batches[:args.batch], device=device)
        del batches[:args.batch]
        x, y = xs["train"][idx], ys["train"][idx]
        if args.aug == "shift":
            x = random_shift(x, 4, gen)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        run_loss += loss.item() * len(y)
        run_correct += int((logits.argmax(1) == y).sum())
        run_seen += len(y)

        if step in eval_steps:
            vd, td = logit_diff(model, xs["val"]), logit_diff(model, xs["test"])
            logged["step"].append(step)
            logged["val"].append(vd)
            logged["test"].append(td)
            val_major = float(((vd > 0) == (val["label"] == 1))[own_val].mean())
            t = cell_metrics(td > 0, test["label"], test["view"], tasks)  # diagnostics only
            history.append({"step": step, "lr": sched.get_last_lr()[0], "train_loss": run_loss / run_seen,
                            "train_acc": run_correct / run_seen, "val_majority_acc": val_major,
                            "test_majority_acc": t["majority_acc"], "test_conflict_acc": t["conflict_acc"]})
            run_loss, run_correct, run_seen = 0.0, 0, 0
            if args.save_model and step in cands and val_major >= best_major["acc"]:
                best_major = {"acc": val_major, "state": copy.deepcopy(model.state_dict())}
            print(f"step {step:5d}  train loss {history[-1]['train_loss']:.4f} acc {history[-1]['train_acc']:.3f}  "
                  f"val majority acc {val_major:.3f}  [test maj {t['majority_acc']:.3f} conf {t['conflict_acc']:.3f}]"
                  + ("  (candidate)" if step in cands else ""), flush=True)

    # ---- selection, from the logged outputs at the candidate checkpoints ----
    steps_logged = np.array(logged["step"])
    val_d, test_d = np.stack(logged["val"]), np.stack(logged["test"])
    ci = np.array([int(np.flatnonzero(steps_logged == c)[0]) for c in cands])
    val_correct = (val_d[ci] > 0) == (val["label"] == 1)[None]
    test_at = [cell_metrics(test_d[i] > 0, test["label"], test["view"], tasks, rho=rho) for i in ci]
    n_val_demos = int(val["item"].max()) + 1

    major = int(select_candidates(val_correct, val, majority_split(n_val_demos))[0])
    splits = practitioner_splits(args.seed, args.n, args.m, n_val_demos)
    prac = select_candidates(val_correct, val, splits)
    chosen = [test_at[i] for i in prac]
    practitioner = {
        "n_splits": int(len(splits)), "p_counterexample": args.m / args.n,
        "frac_splits_with_counterexample": float(splits.any(axis=(1, 2)).mean()),
        "chosen_step_counts": {str(cands[i]): int((prac == i).sum()) for i in range(len(cands)) if (prac == i).any()},
        "test_conflict_acc": summarize_values([c["conflict_acc"] for c in chosen]),
        "test_majority_acc": summarize_values([c["majority_acc"] for c in chosen]),
        "test_cells": {k: float(np.mean([c["cells"][k]["acc"] for c in chosen])) for k in chosen[0]["cells"]},
    }
    test_m = test_at[major]
    elapsed = time.time() - t_start
    print(f"majority-only selection: step {cands[major]}; test majority {test_m['majority_acc']:.3f}, conflict "
          f"{test_m['conflict_acc']:.3f} (" + ", ".join(f"{k} {c['acc']:.3f}" for k, c in test_m["cells"].items())
          + f"). Practitioner (mean over {len(splits)} splits): conflict "
          f"{practitioner['test_conflict_acc']['mean']:.3f} +- {practitioner['test_conflict_acc']['std']:.3f}; "
          f"{elapsed:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "planner": "discriminative", "model": "resnet18_gn", **info,
        "train_rows": int(n_train), "train_minority_rows": int(train["minority"].sum()),
        "hparams": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "selection": {"candidate_steps": cands, "tie_break": "latest", "main_rule": "majority_only"},
        "selected_step": cands[major],
        "val": {"majority_acc": float(val_correct[major][own_val].mean())},
        "test": test_m,
        "practitioner": practitioner,
        "history": history,
        "device": str(device), "torch": torch.__version__, "elapsed_s": elapsed,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(args.out / "logits.npz", steps=steps_logged, candidate_steps=np.array(cands),
                        val_logit_diff=val_d, test_logit_diff=test_d,
                        **{f"val_{k}": val[k] for k in ("label", "view", "item", "azimuth")},
                        **{f"test_{k}": test[k] for k in ("label", "view", "item", "azimuth")})
    if args.save_model:
        torch.save(best_major["state"], args.out / "model.pt")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
