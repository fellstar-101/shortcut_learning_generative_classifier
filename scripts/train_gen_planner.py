"""Train and evaluate the generative planner (class-conditional diffusion UNet from scratch) on one dataset
configuration. The counterpart of train_planner.py: same training images, same input resolution, same checkpoint
selection; see src/slgc/diffusion.py for the model and the classification rule.

The model learns p(o | y) by denoising (it is given the label, never asked for it) and classifies an image by the
label under which its denoising error is lowest, averaged over a fixed bank of N noise samples shared by both labels,
every image and every checkpoint. The score difference e_A - e_B (> 0 means task B) plays the role of the
discriminative planner's logit difference. Evaluation uses an exponential moving average (EMA) of the weights.

Checkpoint selection is identical to the discriminative planner's (src/slgc/planner_common.py): 10 candidates fixed in
advance, majority-only validation (main), simulated practitioner validation (robustness check). Scoring is the costly
part, so validation images are scored at every candidate, and test images afterwards only at the candidates some rule
picks (--test-all-candidates scores all of them, e.g. for effective-robustness plots; --test-last adds the last
candidate, for a selection-free comparison at the end of training). The numbers the rules produce are the same either
way. --no-test skips the test set entirely (hyperparameter pilots: ID validation only).

Writes to --out: results.json (same layout as the discriminative planner's, planner "generative") and scores.npz
(score differences at every candidate, NaN where not scored, and the per-noise-sample errors, so the t-weighting and
the number of noise samples can be re-examined later).

Each candidate's log line also gives, over own-range validation images, the median |e_A - e_B| and the median Monte
Carlo standard error of that difference (diffusion.score_se). --precision-check additionally scores the own-range
validation images in float32 (TF32 off) at every candidate and logs how far the autocast score differences are from
the float32 ones (a check of the measuring instrument; its time is logged separately and not counted as scoring).

Example:
    python scripts/train_gen_planner.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 0 \\
        --out outputs/runs/pair2-9_c35-55_r5/gen_px84_n40_m0_seed0
"""

import argparse
import copy
import json
import sys
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.planner_common import (  # noqa: E402
    CANDIDATES, candidate_steps, cell_metrics, load_run_data, needed_candidates, prepare_images, selection_choices,
    selection_summary, torch_device,
)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="dataset directory from build_planner_data.py")
    ap.add_argument("--seed", type=int, required=True, help="selects the pool file, demo order and model init")
    ap.add_argument("--n", type=int, required=True, help="training demos per task (max 40; table-colour datasets: units, max 40 x draws)")
    ap.add_argument("--m", type=int, default=0, help="of which counterexamples (rendered from the other range, or with the other colour)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-size", type=int, default=84)
    ap.add_argument("--steps", type=int, default=4000,
                    help="training steps (default from the validation-only pilots: lowest majority validation loss)")
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--warmup", type=int, default=500, help="linear warm-up steps, then constant")
    ap.add_argument("--ema", type=float, default=0.999, help="EMA decay of the evaluated weights")
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--ch", type=int, default=48, help="UNet base channels")
    ap.add_argument("--mults", type=int, nargs="+", default=[1, 2, 4], help="channel multiplier per resolution")
    ap.add_argument("--blocks", type=int, default=2, help="residual blocks per resolution")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--noise-samples", type=int, default=100, help="N, noise samples per image and label")
    ap.add_argument("--noise-seed", type=int, default=0, help="seed of the noise bank (the same for every run)")
    ap.add_argument("--eval-batch", type=int, default=128,
                    help="noisy inputs per forward pass when scoring (halved automatically on GPU out-of-memory)")
    ap.add_argument("--log-every", type=int, default=500, help="training-loss logging interval")
    ap.add_argument("--test-all-candidates", action="store_true", help="score test images at every candidate")
    ap.add_argument("--no-test", action="store_true", help="never score test images (ID-only pilots)")
    ap.add_argument("--test-last", action="store_true",
                    help="also score test images at the last candidate (end of training), whatever the rules pick")
    ap.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="fp16",
                    help="autocast on CUDA. fp16 / bf16: that type on every GPU (fp16 scores agree with float32 to "
                         "about 1%% of the Monte Carlo noise, so every run is measured alike whatever its GPU); auto: "
                         "bfloat16 on Ampere or newer, else float16; off: float32 (TF32 still allowed)")
    ap.add_argument("--precision-check", action="store_true",
                    help="also score own-range validation images in float32 with TF32 off at every candidate")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--save-model", action="store_true",
                    help="also save the EMA weights chosen by the main (majority-only) rule")
    args = ap.parse_args()

    import torch

    from slgc.diffusion import NoiseBank, UNet, cosine_alpha_bar, denoising_errors, diffusion_loss, score_se

    t_start = time.time()
    device = torch_device(args.device)
    torch.manual_seed(args.seed)
    gen = torch.Generator(device=device).manual_seed(args.seed)
    order_rng = np.random.default_rng([args.seed, 1])
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
    amp_dtype = None
    if device.type == "cuda" and args.amp != "off":
        if args.amp == "auto":
            # bfloat16 natively from Ampere (8.0) on; older GPUs (e.g. Turing) would only emulate it, so float16 there.
            amp_dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
        else:
            amp_dtype = {"fp16": torch.float16, "bf16": torch.bfloat16}[args.amp]
    autocast = (lambda: torch.autocast("cuda", dtype=amp_dtype)) if amp_dtype else nullcontext
    scaler = torch.amp.GradScaler("cuda", enabled=amp_dtype == torch.float16)

    train, val, test, info = load_run_data(args.data, args.seed, args.n, args.m)
    tasks, rho = info["pair"], info["rho"]
    if info["development_only"]:
        print(f"WARNING: software-rendered images ({info['renderer']['renderer']}): results are development-only",
              flush=True)
    xs = {"train": prepare_images(train["images"], args.input_size, device),
          "val": prepare_images(val["images"], args.input_size, device)}
    y_train = torch.as_tensor(train["label"], device=device)

    model = UNet(num_classes=2, ch=args.ch, mults=tuple(args.mults), blocks=args.blocks, dropout=args.dropout)
    model = model.to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    n_params = sum(p.numel() for p in model.parameters())
    alpha_bar = cosine_alpha_bar().to(device)
    bank = NoiseBank(args.noise_samples, (3, args.input_size, args.input_size), seed=args.noise_seed)
    assert bool((bank.t[1:] >= bank.t[:-1]).all()), "score_se needs the noise samples in increasing t"
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    print(f"{info['dataset']} seed {args.seed}: n={args.n} m={args.m} rho={rho:.3f}; {len(train['label'])} train / "
          f"{len(val['label'])} val / {len(test['label'])} test images; UNet {n_params / 1e6:.1f}M parameters; "
          f"N={args.noise_samples} noise samples; amp {amp_dtype}; device {device}", flush=True)

    def score(x, fp32=False):
        """Per-sample errors (images, 2, N) and the score difference e_A - e_B (> 0 means task B). fp32: no autocast
        and TF32 off (the precision check's reference)."""
        if device.type == "cuda":
            torch.cuda.empty_cache()  # hand back the training step's cached activations before the large passes
        if not fp32:
            with autocast():
                err = denoising_errors(ema, x, alpha_bar, bank, batch=args.eval_batch)
        else:
            tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
            try:
                err = denoising_errors(ema, x, alpha_bar, bank, batch=args.eval_batch)
            finally:
                torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32
        mean = err.mean(2)
        return err, (mean[:, 0] - mean[:, 1]).numpy()

    cands = candidate_steps(args.steps, CANDIDATES)
    own_val = val["label"] == val["view"]
    val_y = torch.as_tensor(val["label"])
    n_train, batches, history = len(train["label"]), [], []
    val_err, val_d, ema_states, eval_s = [], [], [], 0.0
    val_d32, check_s = [], 0.0  # --precision-check: float32 score differences (NaN on other-range images) and time
    run_loss, run_seen, t_train = 0.0, 0, time.time()
    for step in range(1, args.steps + 1):
        if len(batches) < args.batch:  # sample without replacement within an epoch
            batches.extend(order_rng.permutation(n_train).tolist())
        idx = torch.as_tensor(batches[:args.batch], device=device)
        del batches[:args.batch]
        with autocast():
            loss = diffusion_loss(model, xs["train"][idx], y_train[idx], alpha_bar, generator=gen)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(opt)
        scaler.update()
        sched.step()
        decay = min(args.ema, (1 + step) / (10 + step))
        with torch.no_grad():
            for pe, p in zip(ema.parameters(), model.parameters()):
                pe.lerp_(p, 1 - decay)
        run_loss += loss.item() * len(idx)
        run_seen += len(idx)

        if step % args.log_every == 0 or step in cands:
            entry = {"step": step, "lr": sched.get_last_lr()[0], "train_loss": run_loss / run_seen}
            run_loss, run_seen = 0.0, 0
            msg = f"step {step:6d}  train loss {entry['train_loss']:.4f}"
            if step in cands:
                t0 = time.time()
                err, d = score(xs["val"])
                eval_s += time.time() - t0
                val_err.append(err.half().numpy())
                val_d.append(d)
                ema_states.append({k: v.detach().to("cpu", copy=True) for k, v in ema.state_dict().items()})
                true_err = err.mean(2).gather(1, val_y[:, None])[:, 0].numpy()
                se, se_upper = (v.numpy()[own_val] for v in score_se(err))
                entry.update({"val_majority_acc": float(((d > 0) == (val["label"] == 1))[own_val].mean()),
                              "val_majority_loss": float(true_err[own_val].mean()), "eval_s": time.time() - t0,
                              "val_majority_absdiff_median": float(np.median(np.abs(d[own_val]))),
                              "val_majority_se_median": float(np.median(se)),
                              "val_majority_se_upper_median": float(np.median(se_upper))})
                msg += (f"  val majority acc {entry['val_majority_acc']:.3f} loss {entry['val_majority_loss']:.5f}"
                        f"  |diff| med {entry['val_majority_absdiff_median']:.2e} SE med "
                        f"{entry['val_majority_se_median']:.1e} (upper {entry['val_majority_se_upper_median']:.1e})"
                        f"  (candidate; scored in {entry['eval_s']:.0f}s)")
                if args.precision_check:
                    t1 = time.time()
                    d32 = np.full(len(d), np.nan, dtype=np.float32)
                    d32[own_val] = score(xs["val"][torch.as_tensor(own_val, device=device)], fp32=True)[1]
                    gap = np.abs(d - d32)[own_val]
                    entry["precision_check"] = {
                        "rms": float(np.sqrt(np.mean(gap ** 2))), "max": float(gap.max()),
                        "decisions_differ": int(((d > 0) != (d32 > 0))[own_val].sum()), "s": time.time() - t1}
                    check_s += time.time() - t1
                    val_d32.append(d32)
                    c = entry["precision_check"]
                    msg += (f"\n        precision check (own-range val, {amp_dtype} vs float32): |gap| rms {c['rms']:.1e}"
                            f" max {c['max']:.1e}, decisions differ {c['decisions_differ']}/{int(own_val.sum())}"
                            f" [{c['s']:.0f}s]")
            history.append(entry)
            print(msg + f"  [{time.time() - t_train:.0f}s]", flush=True)
    train_s = time.time() - t_train - eval_s - check_s

    # ---- test scores: at the candidates the rules pick (or all), from the saved EMA weights ----
    val_d = np.stack(val_d)
    test_d, test_err, scored = None, None, []
    if not args.no_test:
        choices = selection_choices(val_d, cands, cands, val, args.seed, args.n, args.m)
        scored = list(range(len(cands))) if args.test_all_candidates else needed_candidates(choices)
        if args.test_last:
            scored = sorted(set(scored) | {len(cands) - 1})
        xs["test"] = prepare_images(test["images"], args.input_size, device)
        test_d = np.full((len(cands), len(test["label"])), np.nan, dtype=np.float32)
        test_err = np.full((len(cands), len(test["label"]), 2, args.noise_samples), np.nan, dtype=np.float16)
        t0 = time.time()
        for i in scored:
            ema.load_state_dict(ema_states[i])
            err, test_d[i] = score(xs["test"])
            test_err[i] = err.half().numpy()
            t = cell_metrics(test_d[i] > 0, test["label"], test["view"], tasks)  # diagnostics only
            print(f"test at step {cands[i]}: majority {t['majority_acc']:.3f}, conflict {t['conflict_acc']:.3f}",
                  flush=True)
        eval_s += time.time() - t0

    sel = selection_summary(val_d, test_d, cands, cands, val, test, tasks, rho, args.seed, args.n, args.m)
    test_m, practitioner = sel["test"], sel["practitioner"]
    elapsed = time.time() - t_start
    msg = f"majority-only selection: step {sel['selected_step']} (val majority acc {sel['val_majority_acc']:.3f})"
    if test_m is not None:
        msg += (f"; test majority {test_m['majority_acc']:.3f}, conflict {test_m['conflict_acc']:.3f} ("
                + ", ".join(f"{k} {c['acc']:.3f}" for k, c in test_m["cells"].items())
                + f"). Practitioner (mean over {practitioner['n_splits']} splits): conflict "
                f"{practitioner['test_conflict_acc']['mean']:.3f} +- {practitioner['test_conflict_acc']['std']:.3f}")
    print(msg + f"; training {train_s:.0f}s, scoring {eval_s:.0f}s"
          + (f", precision check {check_s:.0f}s" if args.precision_check else "") + f", total {elapsed:.0f}s", flush=True)

    args.out.mkdir(parents=True, exist_ok=True)
    results = {
        "planner": "generative", "model": "unet", "n_params": int(n_params), **info,
        "train_rows": int(n_train), "train_minority_rows": int(train["minority"].sum()),
        "hparams": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
        "noise_bank": {"n": args.noise_samples, "seed": args.noise_seed, "t": bank.t.tolist()},
        "amp": str(amp_dtype),
        "selection": {"candidate_steps": cands, "tie_break": "latest", "main_rule": "majority_only",
                      "test_scored_at": [cands[i] for i in scored]},
        "selected_step": sel["selected_step"],
        "val": {"majority_acc": sel["val_majority_acc"]},
        "test": test_m,
        "practitioner": practitioner,
        "history": history,
        "device": str(device), "torch": torch.__version__,
        "train_s": train_s, "eval_s": eval_s, "precision_check_s": check_s, "elapsed_s": elapsed,
    }
    (args.out / "results.json").write_text(json.dumps(results, indent=1))
    extra = {} if test_d is None else {
        "test_score_diff": test_d, "test_errors": test_err,
        **{f"test_{k}": test[k] for k in ("label", "view", "item", "azimuth")}}
    np.savez_compressed(args.out / "scores.npz", candidate_steps=np.array(cands), noise_t=bank.t.numpy(),
                        val_score_diff=val_d, val_errors=np.stack(val_err),
                        **{f"val_{k}": val[k] for k in ("label", "view", "item", "azimuth")}, **extra,
                        **({"val_fp32_score_diff": np.stack(val_d32)} if val_d32 else {}))
    if args.save_model:
        try:  # a failed save (e.g. disk quota) must not stop the job's remaining runs: results are already written
            torch.save(ema_states[sel["major"]], args.out / "model.pt")
        except Exception as e:  # noqa: BLE001
            print(f"WARNING: could not save the model ({e}); results.json and scores.npz are complete", flush=True)
    print(f"wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
