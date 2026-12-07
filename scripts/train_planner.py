"""Train and evaluate the discriminative planner (ResNet-18 from scratch) on one dataset configuration.

The training set is n demos per task from the dataset's pool, m of them counterexamples rendered from the other
task's viewpoint range (rho = 1 - m/n); see src/slgc/planner_data.py.

Model selection uses ID validation only: the rho-weighted mean of majority-cell and conflict-cell accuracy on the
held-out validation demos, ties broken by the rho-weighted validation loss. At rho = 1 the conflict cells get weight
0. Test metrics are logged during training for diagnostics (effective-robustness plots), never used for selection.

Writes to --out: results.json (configuration, selected step, validation and test metrics per cell, training
history) and predictions.npz (test and validation predictions of the selected model).

Example:
    python scripts/train_planner.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 0 \\
        --out outputs/runs/pair2-9_c35-55_r5/disc_n40_m0_seed0
"""

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.planner_common import cell_metrics, load_run_data, prepare_images, selection_key, torch_device  # noqa: E402


def random_shift(x, pad, gen):
    """Shift each image by up to `pad` pixels in x and y (edge padding, then crop back), as in DrQ."""
    import torch
    import torch.nn.functional as F

    h, w = x.shape[-2:]
    xp = F.pad(x, (pad, pad, pad, pad), mode="replicate")
    off = torch.randint(0, 2 * pad + 1, (len(x), 2), generator=gen).tolist()
    return torch.stack([xp[i, :, oy:oy + h, ox:ox + w] for i, (oy, ox) in enumerate(off)])


def predict(model, x, y, batch=256):
    """Class-1 probability and per-sample cross-entropy, as numpy arrays."""
    import torch
    import torch.nn.functional as F

    model.eval()
    with torch.no_grad():
        logits = torch.cat([model(x[i:i + batch]).float() for i in range(0, len(x), batch)])
        loss = F.cross_entropy(logits, y, reduction="none")
    model.train()
    return logits.softmax(1)[:, 1].cpu().numpy(), loss.cpu().numpy()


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
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--aug", choices=["none", "shift"], default="none", help="shift: random shifts up to 4 px")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-model", action="store_true", help="also save the selected weights (45 MB)")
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

    def evaluate(split, d):
        prob, loss = predict(model, xs[split], ys[split])
        return prob, cell_metrics(prob > 0.5, d["label"], d["view"], tasks, rho=rho, loss=loss)

    n_train, batches, history = len(train["label"]), [], []
    best = {"key": None}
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

        if step % args.eval_every == 0 or step == args.steps:
            _, v = evaluate("val", val)
            _, t = evaluate("test", test)  # diagnostics only
            rec = {"step": step, "lr": sched.get_last_lr()[0], "train_loss": run_loss / run_seen,
                   "train_acc": run_correct / run_seen, "val_id_acc": v["id_acc"], "val_id_loss": v["id_loss"],
                   "val_majority_acc": v["majority_acc"], "val_conflict_acc": v["conflict_acc"],
                   "test_majority_acc": t["majority_acc"], "test_conflict_acc": t["conflict_acc"]}
            history.append(rec)
            run_loss, run_correct, run_seen = 0.0, 0, 0
            key = selection_key(v)
            if best["key"] is None or key > best["key"]:
                best = {"key": key, "step": step, "state": copy.deepcopy(model.state_dict())}
            print(f"step {step:5d}  train loss {rec['train_loss']:.4f} acc {rec['train_acc']:.3f}  "
                  f"val id acc {v['id_acc']:.3f} loss {v['id_loss']:.4f}  "
                  f"[test maj {t['majority_acc']:.3f} conf {t['conflict_acc']:.3f}]", flush=True)

    model.load_state_dict(best["state"])
    val_prob, val_m = evaluate("val", val)
    test_prob, test_m = evaluate("test", test)
    elapsed = time.time() - t_start
    print(f"selected step {best['step']}: val id acc {val_m['id_acc']:.3f}; test majority {test_m['majority_acc']:.3f}, "
          f"conflict {test_m['conflict_acc']:.3f} (" + ", ".join(f"{k} {c['acc']:.3f}" for k, c in
                                                      test_m["cells"].items()) + f"); {elapsed:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "planner": "discriminative", "model": "resnet18_gn", **info,
        "train_rows": int(n_train), "train_minority_rows": int(train["minority"].sum()),
        "hparams": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "selected_step": best["step"], "val": val_m, "test": test_m, "history": history,
        "device": str(device), "torch": torch.__version__, "elapsed_s": elapsed,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    np.savez_compressed(args.out / "predictions.npz",
                        test_prob=test_prob, test_label=test["label"], test_view=test["view"],
                        test_azimuth=test["azimuth"], test_item=test["item"],
                        val_prob=val_prob, val_label=val["label"], val_view=val["view"],
                        val_azimuth=val["azimuth"], val_item=val["item"])
    if args.save_model:
        torch.save(best["state"], args.out / "model.pt")
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
