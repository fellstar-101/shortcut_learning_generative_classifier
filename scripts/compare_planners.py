"""Paired comparison of the generative and discriminative planners at one (bowl spread, m), over seeds and distances.

Analyses fixed in advance (Dec 10, before seeds 3-9 existed):
  H2: per seed, generative minus discriminative test conflict accuracy, averaged over the distances d;
      paired t-test and exact sign test over seeds.
  H4: per seed, I = (disc at the smallest d - disc at the largest d) - (gen at the smallest d - gen at the largest d);
      same tests. I > 0: the discriminative planner loses more as the two viewpoint ranges move apart.
Both are reported for all seeds and for the replication seeds alone (those not seen when the analysis was fixed).
Also: the seed-to-seed spread per distance, which conflict cell each planner's errors fall in (exploratory), whether
both planners trained and tested on identical images, and any missing runs. A seed enters the tests only if all its
runs exist. Standard library only.

    python3 scripts/compare_planners.py --gen outputs/gen_grid --disc outputs/disc_grid --spread 4 --m 1 \\
        --seeds 0-9 --replication-seeds 3-9
"""

import argparse
import collections
import glob
import json
import math
import statistics


def seed_list(text):
    out = []
    for part in text.split(","):
        a, _, b = part.partition("-")
        out.extend(range(int(a), int(b or a) + 1))
    return out


def betai(a, b, x):
    """Regularized incomplete beta I_x(a, b) (continued fraction, Numerical Recipes)."""
    if x <= 0 or x >= 1:
        return 0.0 if x <= 0 else 1.0
    lbeta = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1 - x)
    if x > (a + 1) / (a + b + 2):
        return 1.0 - betai(b, a, 1 - x)
    c, d = 1.0, 1.0 - (a + b) * x / (a + 1)
    d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
    h = d
    for m in range(1, 300):
        for num in (m * (b - m) * x / ((a + 2 * m - 1) * (a + 2 * m)),
                    -(a + m) * (a + b + m) * x / ((a + 2 * m) * (a + 2 * m + 1))):
            d = 1.0 + num * d
            d = 1.0 / (d if abs(d) > 1e-300 else 1e-300)
            c = 1.0 + num / c
            c = c if abs(c) > 1e-300 else 1e-300
            h *= d * c
    return math.exp(lbeta) * h / a


def t_two_sided_p(t, df):
    """Two-sided p-value of Student's t with df degrees of freedom."""
    return betai(df / 2, 0.5, df / (df + t * t))


def t_critical(df, level=0.95):
    """t such that P(|T| > t) = 1 - level for Student's t with df degrees of freedom (bisection)."""
    lo, hi = 0.0, 1e4
    for _ in range(200):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if t_two_sided_p(mid, df) > 1 - level else (lo, mid)
    return (lo + hi) / 2


def tests(values):
    """Mean, sd, 95% t confidence interval for the mean, paired t, two-sided p; exact two-sided sign test."""
    n = len(values)
    mean = statistics.fmean(values)
    sd = statistics.stdev(values) if n > 1 else float("nan")
    if n > 1 and sd > 0:
        t = mean / (sd / math.sqrt(n))
        p = t_two_sided_p(t, n - 1)
        half = t_critical(n - 1) * sd / math.sqrt(n)
        ci = f"95% CI [{mean - half:+.3f}, {mean + half:+.3f}]"
    else:
        t, p, ci = float("nan"), float("nan"), "95% CI -"
    pos, neg = sum(v > 0 for v in values), sum(v < 0 for v in values)
    k, nz = min(pos, neg), pos + neg
    p_sign = min(1.0, 2 * sum(math.comb(nz, i) for i in range(k + 1)) / 2 ** nz) if nz else float("nan")
    return (f"n={n} mean {mean:+.3f} sd {sd:.3f} {ci} | t={t:.2f} df={n - 1} p={p:.3f} | "
            f"sign {pos}+ {neg}- p={p_sign:.3f}")


def f(v):
    return f"{v:.3f}".lstrip("0") if v < 1 else "1.00"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gen", default="outputs/gen_grid")
    ap.add_argument("--disc", default="outputs/disc_grid")
    ap.add_argument("--pair", default="2+9")
    ap.add_argument("--spread", type=float, default=4.0, help="bowl spread s (cm)")
    ap.add_argument("--m", type=int, default=1)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--size", type=int, default=84)
    ap.add_argument("--seeds", type=seed_list, default=seed_list("0-9"))
    ap.add_argument("--replication-seeds", type=seed_list, default=seed_list("3-9"))
    args = ap.parse_args()
    a, b = args.pair.split("+")

    runs, hashes = {}, collections.defaultdict(lambda: collections.defaultdict(set))
    for tag, root, prefix in (("gen", args.gen, "gen"), ("disc", args.disc, "disc")):
        for p in glob.glob(f"{root}/pair{a}-{b}_c*/{prefix}_px{args.size}_n{args.n}_m{args.m}_seed*/results.json"):
            r = json.load(open(p))
            if r.get("spread_cm", 0.0) != args.spread or r["seed"] not in args.seeds:
                continue
            d = int(round(r["centres"][1] - r["centres"][0]))
            cells = r["test"]["cells"]
            runs[(tag, d, r["seed"])] = {"conflict": r["test"]["conflict_acc"], "majority": r["test"]["majority_acc"],
                                         f"t{a}v{b}": cells[f"task{a}_view{b}"]["acc"],
                                         f"t{b}v{a}": cells[f"task{b}_view{a}"]["acc"]}
            for name, h in r["sha256"].items():
                hashes[(r["dataset"], name)][tag].add(h)
    dists = sorted({d for _, d, _ in runs})
    if not dists:
        raise SystemExit("no runs found")
    print(f"pair {args.pair}, bowl spread {args.spread:g} cm, n={args.n}, m={args.m}, {args.size} px; distances "
          f"{' '.join(map(str, dists))}; seeds {args.seeds[0]}-{args.seeds[-1]} "
          f"(replication {args.replication_seeds[0]}-{args.replication_seeds[-1]})")
    missing = [(tag, d, s) for tag in ("gen", "disc") for d in dists for s in args.seeds if (tag, d, s) not in runs]
    print(f"runs: {len(runs)} of {2 * len(dists) * len(args.seeds)}" + (f"; MISSING {missing}" if missing else ""))
    both = {k: v for k, v in hashes.items() if v["gen"] and v["disc"]}
    diff = sorted(k for k, v in both.items() if len(v["gen"] | v["disc"]) > 1)
    print(f"images: {len(both) - len(diff)} of {len(both)} shared dataset files identical between the planners"
          + (f"; DIFFERENT: {diff}" if diff else ""))
    low = [k for k, v in runs.items() if v["majority"] < 1]
    if low:
        print(f"normal-scene accuracy below 1: {low}")

    complete = [s for s in args.seeds if all((tag, d, s) in runs for tag in ("gen", "disc") for d in dists)]
    lo, hi = dists[0], dists[-1]
    print(f"\ntest conflict accuracy per seed: gen disc (gen - disc) for each d; H2 = mean of the differences; "
          f"H4: I = (disc d={lo} - disc d={hi}) - (gen d={lo} - gen d={hi})")
    h2, h4 = {}, {}
    for s in complete:
        g = {d: runs[("gen", d, s)]["conflict"] for d in dists}
        c = {d: runs[("disc", d, s)]["conflict"] for d in dists}
        h2[s] = statistics.fmean(g[d] - c[d] for d in dists)
        h4[s] = (c[lo] - c[hi]) - (g[lo] - g[hi])
        print(f"  seed {s}: " + " | ".join(f"d={d} {f(g[d])} {f(c[d])} ({g[d] - c[d]:+.3f})" for d in reversed(dists))
              + f" | H2 {h2[s]:+.3f} | I {h4[s]:+.3f}")
    for label, seeds in (("all seeds", complete), ("replication seeds", [s for s in complete if s in args.replication_seeds])):
        if len(seeds) > 1:
            print(f"H2, {label}: " + tests([h2[s] for s in seeds]))
            print(f"H4, {label}: " + tests([h4[s] for s in seeds]))

    print("\nper distance, over complete seeds: mean (seed-to-seed sd) for gen / disc")
    for d in reversed(dists):
        line = []
        for tag in ("gen", "disc"):
            v = [runs[(tag, d, s)]["conflict"] for s in complete]
            line.append(f"{tag} {statistics.fmean(v):.3f} ({statistics.stdev(v) if len(v) > 1 else float('nan'):.3f})")
            rep = [runs[(tag, d, s)]["conflict"] for s in complete if s in args.replication_seeds]
            if len(rep) > 1:
                line[-1] += f" [replication sd {statistics.stdev(rep):.3f}]"
        print(f"  d={d}: " + " / ".join(line))

    print(f"\nconflict cells (exploratory): runs where task {b} seen from {a}'s range scores lower / higher / equal "
          f"than task {a} seen from {b}'s range, and mean of each cell")
    for label, seeds in (("all seeds", complete), ("replication seeds", [s for s in complete if s in args.replication_seeds])):
        for tag in ("gen", "disc"):
            rs = [runs[(tag, d, s)] for d in dists for s in seeds]
            if not rs:
                continue
            lower = sum(r[f"t{b}v{a}"] < r[f"t{a}v{b}"] for r in rs)
            higher = sum(r[f"t{b}v{a}"] > r[f"t{a}v{b}"] for r in rs)
            print(f"  {label}, {tag}: {lower} / {higher} / {len(rs) - lower - higher} of {len(rs)}; mean task{a}_view{b} "
                  f"{statistics.fmean(r[f't{a}v{b}'] for r in rs):.3f}, task{b}_view{a} "
                  f"{statistics.fmean(r[f't{b}v{a}'] for r in rs):.3f}")


if __name__ == "__main__":
    main()
