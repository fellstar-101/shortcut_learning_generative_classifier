"""Summarize planner runs: mean +- std over seeds of the test metrics, one row per configuration.

Reads every results.json under the given folders. Uses only the standard library, so it runs with any Python 3.

    python scripts/summarize_results.py outputs/h1_sweep
    python scripts/summarize_results.py outputs/h1_sweep --csv outputs/h1_sweep/summary.csv

Columns: d = distance between the range centres (deg), or for table-colour runs w = width of the shared azimuth
range (deg; the cue is the table colour, and "view" in the cell names means the colour); s = bowl spread radius (cm;
0 = LIBERO's positions); px = planner input resolution. Test metrics use the main
checkpoint selection (majority-only validation). Conflict acc = mean of the two conflict cells, also shown separately
("A in B's view" = a task-A scene seen from task B's range). "practitioner" = conflict acc under the robustness-check
selection (validation drawn like the training data), averaged over simulated splits; "split spread" = the mean over
seeds of its std over splits (luck of the split), while +- is the std over seeds (luck of training).
"dev" marks configurations with software-rendered (development-only) images.
"""

import argparse
import csv
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def fmt(values):
    if not values:
        return "-"
    mean = statistics.fmean(values)
    return f"{mean:.3f}" if len(values) < 2 else f"{mean:.3f} ± {statistics.stdev(values):.3f}"


def setting(r):
    """(sort key, ranges column, d/w column) of a run's cue configuration; results.json carries its dataset config."""
    if r.get("shortcut") == "table":
        lo, hi = r["azimuths"]
        sfx = f", test seed {r['test_seed']}" if r.get("test_seed", 20000) != 20000 else ""
        if r.get("core") == "shape":  # mug vs bowl (src/slgc/mugbowl.py)
            sfx += f", {r['n_test']} test units per class" if r.get("n_test", 50) != 50 else ""
            return ((2, r.get("distractor", ""), r.get("test_seed", 20000), r.get("n_test", 50)),
                    f"mug vs bowl, {r.get('distractor')}; table colour; azimuth {lo:g}-{hi:g} (both){sfx}", f"w={hi - lo:g}")
        return (1, hi - lo, r.get("test_seed", 20000)), f"table colour; azimuth {lo:g}-{hi:g} (both){sfx}", f"w={hi - lo:g}"
    (ca, cb), rad = r["centres"], r["radius"]
    a, b = r["pair"]
    return (0, abs(cb - ca), 0), f"{a}: {ca - rad:g}-{ca + rad:g}, {b}: {cb - rad:g}-{cb + rad:g}", f"{abs(cb - ca):g}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("roots", type=Path, nargs="+")
    ap.add_argument("--csv", type=Path, default=None, help="also write per-run rows to this CSV file")
    args = ap.parse_args()

    runs = []
    for root in args.roots:
        for p in sorted(root.rglob("results.json")):
            r = json.loads(p.read_text())
            r["_path"] = str(p.parent)
            runs.append(r)
    no_test = [r["_path"] for r in runs if r.get("test") is None]
    if no_test:
        print(f"skipping {len(no_test)} runs without test results (validation-only pilots)", file=sys.stderr)
    runs = [r for r in runs if r.get("test") is not None]
    if not runs:
        sys.exit(f"no results.json with test results under {[str(r) for r in args.roots]}")

    groups = defaultdict(list)
    for r in runs:
        key, ranges, dist = setting(r)
        groups[(r["planner"], tuple(r["pair"]), key, ranges, dist, r.get("spread_cm", 0.0),
                r["hparams"]["input_size"], r["n"], r["m"])].append(r)

    header = ["planner", "pair", "ranges (deg)", "d", "s", "px", "n", "m", "rho", "seeds", "val majority acc",
              "test majority acc", "test conflict acc", "A in B's view", "B in A's view", "practitioner",
              "split spread", "dev"]
    rows = []
    for (planner, pair, _, ranges, dist, spread, px, n, m), rs in sorted(
            groups.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], kv[0][5], kv[0][6], kv[0][7], kv[0][8])):
        a, b = pair
        cells = lambda key: [r["test"]["cells"][key]["acc"] for r in rs]  # noqa: E731
        hp = {json.dumps({k: v for k, v in r["hparams"].items() if k not in ("seed", "out", "data", "device")},
                         sort_keys=True) for r in rs}
        if len(hp) > 1:
            print(f"WARNING: runs of {planner} {pair} {ranges} s={spread:g} {px}px n={n} m={m} differ in hyperparameters",
                  file=sys.stderr)
        rows.append([
            planner, f"{a}+{b}", ranges, dist, f"{spread:g}", px, n, m, f"{1 - m / n:.3f}", len(rs),
            fmt([r["val"]["majority_acc"] for r in rs]),
            fmt([r["test"]["majority_acc"] for r in rs]),
            fmt([r["test"]["conflict_acc"] for r in rs]),
            fmt(cells(f"task{a}_view{b}")), fmt(cells(f"task{b}_view{a}")),
            fmt([r["practitioner"]["test_conflict_acc"]["mean"] for r in rs]),
            f"{statistics.fmean(r['practitioner']['test_conflict_acc']['std'] for r in rs):.3f}",
            "dev" if any(r.get("development_only") for r in rs) else "",
        ])

    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(str(c) for c in row) + " |")

    if args.csv:
        fields = ["planner", "pair", "cue", "spread_cm", "input_size", "n", "m", "rho", "seed", "selected_step",
                  "val_majority_acc", "test_majority_acc", "test_conflict_acc", "cells", "practitioner_conflict_mean",
                  "practitioner_conflict_std", "development_only", "path"]
        with open(args.csv, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(fields)
            for r in runs:
                w.writerow([r["planner"], "+".join(map(str, r["pair"])), setting(r)[1],
                            r.get("spread_cm", 0.0), r["hparams"]["input_size"], r["n"], r["m"], r["rho"], r["seed"],
                            r["selected_step"], r["val"]["majority_acc"], r["test"]["majority_acc"],
                            r["test"]["conflict_acc"], json.dumps({k: c["acc"] for k, c in r["test"]["cells"].items()}),
                            r["practitioner"]["test_conflict_acc"]["mean"],
                            r["practitioner"]["test_conflict_acc"]["std"],
                            r.get("development_only", False), r["_path"]])
        print(f"wrote {args.csv}", file=sys.stderr)


if __name__ == "__main__":
    main()
