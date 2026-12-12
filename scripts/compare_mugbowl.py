"""Paired comparison of the generative and discriminative planners on a mug-vs-bowl dataset (src/slgc/mugbowl.py).

For each m: per seed, both planners' test conflict accuracy (a mug on the blue table, a bowl on the orange one) and
the difference gen - disc, with its 95% t confidence interval, a paired t-test and an exact sign test over seeds
(scripts/compare_planners.py's tests). The primary test, fixed in advance (plan 5.14), is the main version at m=10
(tagged in the output). Three versions of each planner's number:
  main:         the checkpoint chosen by majority-only validation (the selection rule fixed for both planners);
  practitioner: the robustness-check selection, averaged over its simulated splits;
  last:         the last checkpoint, no selection (generative runs need --test-last; otherwise "-").
Also: normal-scene (majority) accuracy, the rho-weighted ID accuracy, conflict accuracy per class, whether both planners
saw identical images, and missing runs. A seed enters a test only if both planners' runs exist. --planners disc (or
gen) reads one planner's runs only, e.g. to read one planner's results while the other's are still running. Standard library only (reads .npz files with a
minimal reader), so it runs on the login node.

    python3 scripts/compare_mugbowl.py outputs/mugbowl/mugbowl_butter_t200_test30000 --ms 10 100 --seeds 3-12
"""

import argparse
import ast
import json
import os
import statistics
import struct
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_planners import seed_list, tests  # noqa: E402


def read_npz(path, names):
    """{name: (flat list, shape)} for little-endian float16/32/64 and int64 arrays in an .npz file."""
    fmt = {"<f2": "e", "<f4": "f", "<f8": "d", "<i8": "q"}
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in names:
            with z.open(f"{name}.npy") as fh:
                raw = fh.read()
            major = raw[6]
            hlen_size = 2 if major == 1 else 4
            hlen = struct.unpack("<H" if hlen_size == 2 else "<I", raw[8:8 + hlen_size])[0]
            start = 8 + hlen_size
            header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
            if header["fortran_order"] or header["descr"] not in fmt:
                raise ValueError(f"{path}:{name}: unsupported array {header}")
            shape = header["shape"]
            count = 1
            for k in shape:
                count *= k
            out[name] = (list(struct.unpack(f"<{count}{fmt[header['descr']]}", raw[start + hlen:])), shape)
    return out


def last_checkpoint(run_dir, planner):
    """Test conflict accuracy (mean of the two conflict cells) and majority accuracy at the last candidate, or None."""
    if planner == "disc":
        z = read_npz(run_dir / "logits.npz", ["steps", "candidate_steps", "test_logit_diff", "test_label", "test_view"])
        steps, last = z["steps"][0], z["candidate_steps"][0][-1]
        row, key = steps.index(last), "test_logit_diff"
    else:
        p = run_dir / "scores.npz"
        z = read_npz(p, ["candidate_steps", "test_score_diff", "test_label", "test_view"])
        row, key = len(z["candidate_steps"][0]) - 1, "test_score_diff"
    vals, (n_rows, n_img) = z[key]
    d = vals[row * n_img:(row + 1) * n_img]
    if any(v != v for v in d):  # NaN: not scored at the last candidate
        return None
    lab, view = z["test_label"][0], z["test_view"][0]
    cell = {}
    for c in (0, 1):
        for v in (0, 1):
            idx = [i for i in range(n_img) if lab[i] == c and view[i] == v]
            cell[(c, v)] = sum((d[i] > 0) == (c == 1) for i in idx) / len(idx)
    return {"conflict": (cell[(0, 1)] + cell[(1, 0)]) / 2, "majority": (cell[(0, 0)] + cell[(1, 1)]) / 2}


def fmt(v):
    return "-" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="run folder of one dataset, e.g. outputs/mugbowl/<dataset>")
    ap.add_argument("--ms", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seeds", type=seed_list, default=seed_list("3-12"))
    ap.add_argument("--planners", nargs="+", choices=["gen", "disc"], default=["gen", "disc"],
                    help="read only these planners' runs (e.g. --planners disc: one planner's results on their own)")
    ap.add_argument("--primary-m", type=int, default=10, help="m of the primary test, fixed in advance (plan 5.14)")
    args = ap.parse_args()
    planners = [p for p in ("gen", "disc") if p in args.planners]

    hashes, problems, n_checked = {}, [], 0
    for m in args.ms:
        runs = {}
        for planner in planners:
            for s in args.seeds:
                d = args.folder / f"{planner}_px{args.size}_n{args.n}_m{m}_seed{s}"
                if not (d / "results.json").exists():
                    continue
                r = json.loads((d / "results.json").read_text())
                if r.get("test") is None:
                    problems.append(f"{d.name}: no test results (validation-only run)")
                    continue
                cells = r["test"]["cells"]
                runs[(planner, s)] = {
                    "main": r["test"]["conflict_acc"], "majority": r["test"]["majority_acc"],
                    "id": r["test"].get("id_acc"),
                    "mug": cells["task0_view1"]["acc"], "bowl": cells["task1_view0"]["acc"],
                    "practitioner": r["practitioner"]["test_conflict_acc"]["mean"], "step": r["selected_step"],
                    "last": last_checkpoint(d, planner), "dev": r.get("development_only", False)}
                last, run = r["selection"]["candidate_steps"][-1], runs[(planner, s)]
                if run["last"] is not None and run["step"] == last:  # same checkpoint, two code paths: must agree
                    n_checked += 1
                    if abs(run["last"]["conflict"] - run["main"]) > 1e-9:
                        problems.append(f"{d.name}: selected the last step, but results.json and the saved scores "
                                        f"disagree ({run['main']:.4f} vs {run['last']['conflict']:.4f})")
                for name, h in r["sha256"].items():
                    hashes.setdefault(name, {}).setdefault(planner, set()).add(h)
        missing = [f"{p} seed {s}" for p in planners for s in args.seeds if (p, s) not in runs]
        complete = [s for s in args.seeds if all((p, s) in runs for p in planners)]
        print(f"\n== m={m} (n={args.n}, rho={1 - m / args.n:.3f}), {args.size} px: {len(runs)} runs"
              + (f"; MISSING {', '.join(missing)}" if missing else ""))
        if any(v["dev"] for v in runs.values()):
            print("   (development-only: software-rendered images)")
        print("   per seed and planner: test conflict acc under the main selection [selected step], practitioner, last "
              "checkpoint; conflict per class (mug on blue, bowl on orange); normal-scene acc")
        for s in args.seeds:
            parts = []
            for p in planners:
                if (p, s) not in runs:
                    parts.append(f"{p} -")
                    continue
                v = runs[(p, s)]
                parts.append(f"{p} {v['main']:.3f} [{v['step']}] prac {v['practitioner']:.3f} last "
                             f"{fmt(v['last'] and v['last']['conflict'])} | mug {v['mug']:.3f} bowl {v['bowl']:.3f} | "
                             f"normal {v['majority']:.3f}")
            if all((p, s) in runs for p in planners):
                if len(planners) == 2:
                    parts.append(f"gen - disc {runs[('gen', s)]['main'] - runs[('disc', s)]['main']:+.3f}")
            elif not any((p, s) in runs for p in planners):
                continue
            print(f"   seed {s}: " + " || ".join(parts))
        for p in planners:
            mine = [s for s in args.seeds if (p, s) in runs]
            if not mine:
                continue
            col = lambda key: [runs[(p, s)][key] for s in mine]  # noqa: E731
            lasts = [runs[(p, s)]["last"]["conflict"] for s in mine if runs[(p, s)]["last"]]
            ids = [x for x in col("id") if x is not None]
            sd = lambda xs: f" (sd {statistics.stdev(xs):.3f})" if len(xs) > 1 else ""  # noqa: E731
            print(f"   {p}, mean over {len(mine)} seeds: conflict main {statistics.fmean(col('main')):.3f}{sd(col('main'))}, "
                  f"practitioner {statistics.fmean(col('practitioner')):.3f}, last "
                  + (f"{statistics.fmean(lasts):.3f}{sd(lasts)} ({len(lasts)} seeds)" if lasts else "-")
                  + f"; normal {statistics.fmean(col('majority')):.3f}"
                  + (f"; ID (rho-weighted) {statistics.fmean(ids):.3f}" if ids else ""))
        if len(planners) < 2:
            continue
        for version in ("main", "practitioner", "last"):
            seeds = [s for s in complete if version != "last" or (runs[("gen", s)]["last"] and runs[("disc", s)]["last"])]
            tag = " [PRIMARY TEST]" if version == "main" and m == args.primary_m else ""
            if not seeds:
                print(f"   {version}{tag}: no seed with both planners")
                continue
            val = (lambda p, s: runs[(p, s)][version]) if version != "last" else \
                (lambda p, s: runs[(p, s)]["last"]["conflict"])
            gm = statistics.fmean(val("gen", s) for s in seeds)
            dm = statistics.fmean(val("disc", s) for s in seeds)
            line = f"   {version}{tag}, seeds with both planners: gen {gm:.3f}, disc {dm:.3f}"
            if len(seeds) > 1:
                line += " | gen - disc: " + tests([val("gen", s) - val("disc", s) for s in seeds])
            print(line)
    if len(planners) == 2:
        diff = sorted(k for k, v in hashes.items() if len(v.get("gen", set()) | v.get("disc", set())) > 1)
        shared = [k for k, v in hashes.items() if v.get("gen") and v.get("disc")]
        print(f"\nimages: {len(shared) - len(diff)} of {len(shared)} dataset files identical between the planners"
              + (f"; DIFFERENT: {diff}" if diff else ""))
    else:
        diff = sorted(k for k, v in hashes.items() if len(v.get(planners[0], set())) > 1)
        print(f"\nimages: {len(hashes) - len(diff)} of {len(hashes)} dataset files identical across this planner's runs"
              + (f"; DIFFERENT: {diff}" if diff else ""))
    print(f"consistency: {n_checked} runs selected their last checkpoint; for those, results.json and the saved "
          f"scores give the same conflict accuracy" + ("" if not any("disagree" in p for p in problems) else " EXCEPT below"))
    for p in problems:
        print(f"note: {p}")


if __name__ == "__main__":
    main()
