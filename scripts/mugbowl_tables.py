"""All results of the mug-vs-bowl finals as markdown tables, for the write-up (standard library only: login node).

Reads the run folders of one dataset (outputs/mugbowl/<dataset>) and, with --data, the dataset itself
(outputs/planner_data/<dataset>). Prints:
  A. per planner and m, means (+- sd over seeds): selected step, validation and test accuracy (normal scenes = cue
     agrees, conflict = cue disagrees, both conflict cells, rho-weighted ID accuracy) under the main selection
     (majority-only validation), the practitioner selection and at the last checkpoint;
  B. paired gen - disc differences over seeds (95% t CI, paired t, exact sign test), for conflict and normal-scene
     accuracy in each version; the primary test (main, conflict, m=10, fixed in advance) is tagged;
  C. every run (appendix table);
  D. Monte Carlo noise of the generative score at the selected checkpoint (plan 5.11, fixed in advance as a reported
     diagnostic): |Delta| in units of its Monte Carlo SE (successive-difference estimate, and s_d/sqrt(N), an upper
     bound), the fraction of decisions within 2 SE, and accuracy recomputed from the stored per-sample errors with all
     N=100 samples and with stratified subsets of 50 and 25 (every 2nd / 4th sample in t order; mean and range over
     the offsets, and the largest change from the N=100 accuracy within a seed); also how often the float16-stored
     errors flip a stored decision;
  E. run time per planner and m, parameter counts;
  F. the dataset: images per split, object size in pixels, redraws, renderer (needs --data).
With --csv, also one row per run.

    python3 scripts/mugbowl_tables.py outputs/mugbowl/mugbowl_butter_t200_test30000 \\
        --data outputs/planner_data/mugbowl_butter_t200_test30000 --csv outputs/mugbowl/mugbowl_runs.csv
"""

import argparse
import csv
import json
import math
import os
import statistics
import sys
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_mugbowl import read_npz  # noqa: E402
from compare_planners import seed_list, t_critical, t_two_sided_p  # noqa: E402

PLANNERS = ("gen", "disc")
NAMES = {"gen": "generative", "disc": "discriminative"}


def ms(xs, digits=3):
    """mean +- sd over seeds."""
    xs = [x for x in xs if x is not None]
    if not xs:
        return "-"
    m = statistics.fmean(xs)
    return f"{m:.{digits}f}" + (f" ± {statistics.stdev(xs):.{digits}f}" if len(xs) > 1 else "")


def paired(values):
    """(mean, sd, ci_lo, ci_hi, t, p, pos, neg, p_sign) of paired differences."""
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        t = mean / (sd / math.sqrt(n))
        p = t_two_sided_p(t, n - 1)
        half = t_critical(n - 1) * sd / math.sqrt(n)
    else:
        t = p = half = float("nan")
    pos, neg = sum(v > 0 for v in values), sum(v < 0 for v in values)
    nz, k = pos + neg, min(pos, neg)
    p_sign = min(1.0, 2 * sum(math.comb(nz, i) for i in range(k + 1)) / 2 ** nz) if nz else float("nan")
    return mean, sd, mean - half, mean + half, t, p, pos, neg, p_sign


def fp(p):
    return "< 0.001" if p < 0.001 else f"{p:.3f}"


def cells_from(d, lab, view):
    acc = {}
    for c in (0, 1):
        for v in (0, 1):
            idx = [i for i in range(len(lab)) if lab[i] == c and view[i] == v]
            acc[(c, v)] = sum((d[i] > 0) == (c == 1) for i in idx) / len(idx)
    return acc


def last_and_mc(run_dir, planner, selected_step, want_mc):
    """Last-checkpoint accuracies, and for the generative planner the Monte Carlo diagnostic at the selected step."""
    out = {"last": None, "mc": None}
    if planner == "disc":
        z = read_npz(run_dir / "logits.npz", ["steps", "candidate_steps", "test_logit_diff", "test_label", "test_view"])
        steps = z["steps"][0]
        row = steps.index(z["candidate_steps"][0][-1])
        key = "test_logit_diff"
    else:
        names = ["candidate_steps", "test_score_diff", "test_label", "test_view"] + (["test_errors"] if want_mc else [])
        z = read_npz(run_dir / "scores.npz", names)
        row = len(z["candidate_steps"][0]) - 1
        key = "test_score_diff"
    vals, (n_rows, n_img) = z[key]
    lab, view = z["test_label"][0], z["test_view"][0]
    d = vals[row * n_img:(row + 1) * n_img]
    if not any(v != v for v in d):
        a = cells_from(d, lab, view)
        out["last"] = {"conflict": (a[(0, 1)] + a[(1, 0)]) / 2, "normal": (a[(0, 0)] + a[(1, 1)]) / 2}
    if planner == "gen" and want_mc:
        cands = z["candidate_steps"][0]
        r = cands.index(selected_step)
        stored = vals[r * n_img:(r + 1) * n_img]
        err, shape = z["test_errors"]
        _, _, two, n = shape
        base = r * n_img * two * n
        res = {"conflict": [], "normal": []}
        flips = 0
        for i in range(n_img):
            o = base + i * two * n
            dk = [err[o + k] - err[o + n + k] for k in range(n)]  # e_A - e_B per noise sample, t increasing
            delta = sum(dk) / n
            sd = statistics.stdev(dk)
            succ = math.sqrt(sum((dk[k + 1] - dk[k]) ** 2 for k in range(n - 1)) / (2 * n * (n - 1)))
            upper = sd / math.sqrt(n)
            correct = lambda x: (x > 0) == (lab[i] == 1)  # noqa: E731
            sub50 = [correct(sum(dk[o2::2]) / len(dk[o2::2])) for o2 in range(2)]
            sub25 = [correct(sum(dk[o4::4]) / len(dk[o4::4])) for o4 in range(4)]
            flips += (delta > 0) != (stored[i] > 0)
            kind = "normal" if lab[i] == view[i] else "conflict"
            res[kind].append({"absz": abs(delta) / succ if succ > 0 else float("inf"),
                              "absz_upper": abs(delta) / upper if upper > 0 else float("inf"),
                              "c100": correct(delta), "c50": sub50, "c25": sub25})
        out["mc"] = {"flips": flips, "n_img": n_img, **res}
    return out


def mc_summary(rs):
    """Per-kind summary of one run's Monte Carlo diagnostic."""
    s = {}
    for kind in ("conflict", "normal"):
        x = rs[kind]
        n = len(x)
        s[kind] = {
            "median_z": statistics.median(r["absz"] for r in x),
            "median_z_upper": statistics.median(r["absz_upper"] for r in x),
            "within2": sum(r["absz"] < 2 for r in x) / n,
            "within2_upper": sum(r["absz_upper"] < 2 for r in x) / n,
            "acc100": sum(r["c100"] for r in x) / n,
            "acc50": [sum(r["c50"][o] for r in x) / n for o in range(2)],
            "acc25": [sum(r["c25"][o] for r in x) / n for o in range(4)],
        }
    return s


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="run folder of one dataset, e.g. outputs/mugbowl/<dataset>")
    ap.add_argument("--data", type=Path, default=None, help="the dataset folder, for table F")
    ap.add_argument("--ms", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seeds", type=seed_list, default=seed_list("3-12"))
    ap.add_argument("--primary-m", type=int, default=10)
    ap.add_argument("--no-mc", action="store_true", help="skip table D (reads the per-sample errors: slower)")
    ap.add_argument("--csv", type=Path, default=None)
    args = ap.parse_args()

    runs, missing = {}, []
    for m in args.ms:
        for p in PLANNERS:
            for s in args.seeds:
                d = args.folder / f"{p}_px{args.size}_n{args.n}_m{m}_seed{s}"
                if not (d / "results.json").exists():
                    missing.append(d.name)
                    continue
                r = json.loads((d / "results.json").read_text())
                if r.get("test") is None:
                    missing.append(d.name + " (no test results)")
                    continue
                t, pr = r["test"], r["practitioner"]
                extra = last_and_mc(d, p, r["selected_step"], want_mc=not args.no_mc)
                runs[(p, m, s)] = {
                    "step": r["selected_step"], "last_step": r["selection"]["candidate_steps"][-1],
                    "val": r["val"]["majority_acc"], "normal": t["majority_acc"], "conflict": t["conflict_acc"],
                    "id": t.get("id_acc"), "mug": t["cells"]["task0_view1"]["acc"],
                    "bowl": t["cells"]["task1_view0"]["acc"],
                    "prac_conflict": pr["test_conflict_acc"]["mean"], "prac_conflict_split_sd": pr["test_conflict_acc"]["std"],
                    "prac_normal": pr["test_majority_acc"]["mean"],
                    "last_conflict": extra["last"] and extra["last"]["conflict"],
                    "last_normal": extra["last"] and extra["last"]["normal"],
                    "mc": mc_summary(extra["mc"]) if extra["mc"] else None,
                    "mc_flips": extra["mc"] and extra["mc"]["flips"], "mc_n": extra["mc"] and extra["mc"]["n_img"],
                    "elapsed": r.get("elapsed_s"), "train_s": r.get("train_s"), "eval_s": r.get("eval_s"),
                    "n_params": r.get("n_params"), "dev": r.get("development_only", False),
                    "sha": r.get("sha256", {}), "path": str(d)}
    print(f"# Mug vs bowl finals: {args.folder}")
    print(f"runs: {len(runs)}" + (f"; MISSING: {', '.join(missing)}" if missing else "; none missing")
          + ("; DEVELOPMENT-ONLY (software-rendered) images present" if any(v["dev"] for v in runs.values()) else ""))
    hashes = {}
    for v in runs.values():
        for k, h in v["sha"].items():
            hashes.setdefault(k, set()).add(h)
    diff = sorted(k for k, h in hashes.items() if len(h) > 1)
    print(f"images: {len(hashes) - len(diff)} of {len(hashes)} dataset files identical across all runs"
          + (f"; DIFFERENT: {diff}" if diff else ""))

    # ---- A ----
    print("\n## A. Results per planner and m (mean ± sd over seeds; test set unless marked val)\n")
    print("Normal = cue agrees with the label (majority); conflict = cue disagrees (mug on blue, bowl on orange); "
          "ID = rho-weighted (rho * normal + (1 - rho) * conflict).\n")
    hdr = ["planner", "m", "rho", "seeds", "selected step: median [range]", "val normal", "normal", "conflict",
           "mug on blue", "bowl on orange", "ID", "practitioner: normal", "practitioner: conflict",
           "practitioner split sd (mean)", "last ckpt: normal", "last ckpt: conflict"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for m in args.ms:
        for p in PLANNERS:
            rs = [runs[(p, m, s)] for s in args.seeds if (p, m, s) in runs]
            if not rs:
                continue
            col = lambda k: [r[k] for r in rs]  # noqa: E731
            steps = col("step")
            print("| " + " | ".join([
                NAMES[p], str(m), f"{1 - m / args.n:.3f}", str(len(rs)),
                f"{statistics.median(steps):g} [{min(steps)}–{max(steps)}] of {rs[0]['last_step']}",
                ms(col("val")), ms(col("normal")), ms(col("conflict")), ms(col("mug")), ms(col("bowl")), ms(col("id")),
                ms(col("prac_normal")), ms(col("prac_conflict")), f"{statistics.fmean(col('prac_conflict_split_sd')):.3f}",
                ms(col("last_normal")), ms(col("last_conflict"))]) + " |")

    # ---- B ----
    print("\n## B. Paired differences, generative − discriminative, over seeds\n")
    hdr = ["m", "selection", "metric", "seeds", "gen", "disc", "mean diff", "sd", "95% CI", "t", "p", "sign (+/−)",
           "sign p"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    for m in args.ms:
        both = [s for s in args.seeds if ("gen", m, s) in runs and ("disc", m, s) in runs]
        for version, keys in (("main", ("conflict", "normal")), ("practitioner", ("prac_conflict", "prac_normal")),
                              ("last checkpoint", ("last_conflict", "last_normal"))):
            for metric, key in zip(("conflict", "normal"), keys):
                ss = [s for s in both if runs[("gen", m, s)][key] is not None and runs[("disc", m, s)][key] is not None]
                if len(ss) < 2:
                    continue
                g = [runs[("gen", m, s)][key] for s in ss]
                c = [runs[("disc", m, s)][key] for s in ss]
                mean, sd, lo, hi, t, p, pos, neg, psg = paired([a - b for a, b in zip(g, c)])
                tag = " **(primary test)**" if (m, version, metric) == (args.primary_m, "main", "conflict") else ""
                print("| " + " | ".join([
                    str(m), version + tag, metric, str(len(ss)), f"{statistics.fmean(g):.3f}", f"{statistics.fmean(c):.3f}",
                    f"{mean:+.3f}", f"{sd:.3f}", f"[{lo:+.3f}, {hi:+.3f}]", f"{t:.2f}", fp(p), f"{pos}/{neg}",
                    fp(psg)]) + " |")

    # ---- C ----
    print("\n## C. Every run (test set; selected step under the main rule)\n")
    hdr = ["m", "seed", "planner", "selected step", "val normal", "normal", "conflict", "mug on blue", "bowl on orange",
           "practitioner conflict", "last normal", "last conflict"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    f3 = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
    for m in args.ms:
        for s in args.seeds:
            for p in PLANNERS:
                r = runs.get((p, m, s))
                if r is None:
                    continue
                print("| " + " | ".join([str(m), str(s), NAMES[p], str(r["step"]), f3(r["val"]), f3(r["normal"]),
                                         f3(r["conflict"]), f3(r["mug"]), f3(r["bowl"]), f3(r["prac_conflict"]),
                                         f3(r["last_normal"]), f3(r["last_conflict"])]) + " |")

    # ---- D ----
    if not args.no_mc:
        print("\n## D. Monte Carlo noise of the generative score (N = 100 noise samples), at the selected checkpoint\n")
        print("z = |Delta| / SE per image (median over images; SE = successive-difference estimate, in brackets the "
              "upper bound s_d/sqrt(N)); 'within 2 SE' = fraction of decisions with z < 2; accuracies recomputed from "
              "the stored float16 per-sample errors; subsets of 50 / 25 samples: mean over offsets and seeds, in brackets "
              "the largest |change| from the N=100 accuracy over offsets and seeds. Means over seeds otherwise.\n")
        hdr = ["m", "images", "seeds", "median z", "within 2 SE", "acc, N=100", "acc, N=50", "acc, N=25",
               "decisions flipped by float16 storage"]
        print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        for m in args.ms:
            rs = [runs[("gen", m, s)] for s in args.seeds if ("gen", m, s) in runs and runs[("gen", m, s)]["mc"]]
            if not rs:
                continue
            for kind in ("conflict", "normal"):
                k = [r["mc"][kind] for r in rs]
                a50 = [statistics.fmean(x["acc50"]) for x in k]
                a25 = [statistics.fmean(x["acc25"]) for x in k]
                print("| " + " | ".join([
                    str(m), kind, str(len(rs)),
                    f"{statistics.fmean(x['median_z'] for x in k):.1f} ({statistics.fmean(x['median_z_upper'] for x in k):.1f})",
                    f"{statistics.fmean(x['within2'] for x in k):.4f} ({statistics.fmean(x['within2_upper'] for x in k):.4f})",
                    f"{statistics.fmean(x['acc100'] for x in k):.3f}",
                    f"{statistics.fmean(a50):.3f} [max |change| {max(abs(a - x['acc100']) for x in k for a in x['acc50']):.4f}]",
                    f"{statistics.fmean(a25):.3f} [max |change| {max(abs(a - x['acc100']) for x in k for a in x['acc25']):.4f}]",
                    f"{sum(r['mc_flips'] for r in rs)} of {sum(r['mc_n'] for r in rs)} test images"
                    if kind == "conflict" else ""]) + " |")
        print("\n(The stored decisions, used in every other table, come from float32 errors; this table recomputes them "
              "from the float16 copies.)")

    # ---- E ----
    print("\n## E. Run time (s per run, mean [min–max] over seeds) and model size\n")
    hdr = ["planner", "m", "total", "training", "scoring (val + test)", "parameters"]
    print("| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
    rng = lambda xs: "-" if not xs else f"{statistics.fmean(xs):.0f} [{min(xs):.0f}–{max(xs):.0f}]"  # noqa: E731
    for m in args.ms:
        for p in PLANNERS:
            rs = [runs[(p, m, s)] for s in args.seeds if (p, m, s) in runs]
            if not rs:
                continue
            g = lambda k: [r[k] for r in rs if r[k] is not None]  # noqa: E731
            npar = sorted(set(g("n_params")))
            print("| " + " | ".join([NAMES[p], str(m), rng(g("elapsed")), rng(g("train_s")), rng(g("eval_s")),
                                     ", ".join(f"{x / 1e6:.2f}M" for x in npar) or "not recorded"]) + " |")
    print("\n(Times depend on the GPU each task ran on: sacct shows the node per task.)")

    # ---- F ----
    if args.data:
        man = json.loads((args.data / "manifest.json").read_text())
        cfg = man["config"]
        print("\n## F. Dataset\n")
        print("config: " + json.dumps({k: cfg[k] for k in cfg}))
        hdr = ["file", "images", "units per class", "object pixels median: mug", "bowl", "min", "redraws",
               "azimuth range (deg)", "renderer"]
        print("\n| " + " | ".join(hdr) + " |\n|" + "---|" * len(hdr))
        names = [f"pool_seed{s}.npz" for s in args.seeds] + ["val.npz", "test.npz"]
        for name in names:
            if name not in man["files"] or not (args.data / name).exists():
                print(f"| {name} | missing | | | | | | | |")
                continue
            z = read_npz(args.data / name, ["label", "target_px", "azimuth", "redraws"])
            lab, px, az = z["label"][0], z["target_px"][0], z["azimuth"][0]
            med = lambda c: statistics.median(px[i] for i in range(len(lab)) if lab[i] == c)  # noqa: E731
            info = man["files"][name]
            ren = info.get("renderer", {})
            ren = ren.get("renderer", ren.get("vendor", "")) if isinstance(ren, dict) else str(ren)
            print("| " + " | ".join([name, str(len(lab)), str(len(lab) // 4), f"{med(0):g}", f"{med(1):g}",
                                     str(min(px)), str(sum(z["redraws"][0])), f"{min(az):.1f}–{max(az):.1f}",
                                     f"{ren} ({info.get('mujoco_gl', '')})"]) + " |")

    if args.csv:
        fields = ["planner", "m", "seed", "step", "val", "normal", "conflict", "id", "mug", "bowl", "prac_normal",
                  "prac_conflict", "prac_conflict_split_sd", "last_normal", "last_conflict", "elapsed", "train_s",
                  "eval_s", "path"]
        with open(args.csv, "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(fields)
            for (p, m, s), r in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][2], kv[0][0])):
                w.writerow([p, m, s] + [r[k] for k in fields[3:]])
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
