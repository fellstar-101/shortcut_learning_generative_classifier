"""Paired comparison of the generative and discriminative planners on a mug-vs-bowl dataset (src/slgc/mugbowl.py).

For each m: per seed, both planners' test conflict accuracy (a mug on the blue table, a bowl on the orange one) and
the difference gen - disc, with a paired t-test and an exact sign test over seeds (scripts/compare_planners.py's
tests). Three versions of each planner's number:
  main:         the checkpoint chosen by majority-only validation (the selection rule fixed for both planners);
  practitioner: the robustness-check selection, averaged over its simulated splits;
  last:         the last checkpoint, no selection (generative runs need --test-last; otherwise "-").
Also: normal-scene (majority) accuracy, conflict accuracy per class, whether both planners saw identical images, and
missing runs. A seed enters a test only if both planners' runs exist. Standard library only (reads .npz files with a
minimal reader), so it runs on the login node.

    python3 scripts/compare_mugbowl.py outputs/mugbowl/mugbowl_butter_t200_test30000 --ms 10 100 --seeds 3-7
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


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folder", type=Path, help="run folder of one dataset, e.g. outputs/mugbowl/<dataset>")
    ap.add_argument("--ms", type=int, nargs="+", default=[10, 100])
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--seeds", type=seed_list, default=seed_list("3-7"))
    args = ap.parse_args()

    hashes, problems = {}, []
    for m in args.ms:
        runs = {}
        for planner in ("gen", "disc"):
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
                    "mug": cells["task0_view1"]["acc"], "bowl": cells["task1_view0"]["acc"],
                    "practitioner": r["practitioner"]["test_conflict_acc"]["mean"], "step": r["selected_step"],
                    "last": last_checkpoint(d, planner), "dev": r.get("development_only", False)}
                for name, h in r["sha256"].items():
                    hashes.setdefault(name, {}).setdefault(planner, set()).add(h)
        missing = [f"{p} seed {s}" for p in ("gen", "disc") for s in args.seeds if (p, s) not in runs]
        complete = [s for s in args.seeds if ("gen", s) in runs and ("disc", s) in runs]
        print(f"\n== m={m} (n={args.n}, rho={1 - m / args.n:.3f}), {args.size} px: {len(runs)} runs"
              + (f"; MISSING {', '.join(missing)}" if missing else ""))
        if any(v["dev"] for v in runs.values()):
            print("   (development-only: software-rendered images)")
        print("   test conflict acc per seed, gen / disc (gen - disc); main selection [selected steps]; "
              "per class mug on blue, bowl on orange; normal-scene acc")
        for s in complete:
            g, c = runs[("gen", s)], runs[("disc", s)]
            print(f"   seed {s}: {g['main']:.3f} / {c['main']:.3f} ({g['main'] - c['main']:+.3f}) [{g['step']}, "
                  f"{c['step']}] | mug {g['mug']:.3f} / {c['mug']:.3f}, bowl {g['bowl']:.3f} / {c['bowl']:.3f} | "
                  f"normal {g['majority']:.3f} / {c['majority']:.3f}")
        for version in ("main", "practitioner", "last"):
            seeds = [s for s in complete if version != "last" or (runs[("gen", s)]["last"] and runs[("disc", s)]["last"])]
            if not seeds:
                print(f"   {version}: -")
                continue
            val = (lambda p, s: runs[(p, s)][version]) if version != "last" else \
                (lambda p, s: runs[(p, s)]["last"]["conflict"])
            gm = statistics.fmean(val("gen", s) for s in seeds)
            dm = statistics.fmean(val("disc", s) for s in seeds)
            line = f"   {version}: gen {gm:.3f}, disc {dm:.3f}"
            if len(seeds) > 1:
                line += " | gen - disc: " + tests([val("gen", s) - val("disc", s) for s in seeds])
            print(line)
    diff = sorted(k for k, v in hashes.items() if len(v.get("gen", set()) | v.get("disc", set())) > 1)
    shared = [k for k, v in hashes.items() if v.get("gen") and v.get("disc")]
    print(f"\nimages: {len(shared) - len(diff)} of {len(shared)} dataset files identical between the planners"
          + (f"; DIFFERENT: {diff}" if diff else ""))
    for p in problems:
        print(f"note: {p}")


if __name__ == "__main__":
    main()
