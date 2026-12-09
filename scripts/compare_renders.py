"""Compare renders of one planner dataset made on different GPUs, and match them to the image hashes runs recorded.

ROOT holds one folder per render (e.g. one per GPU type), each with a dataset's manifest.json and image files, as
jobs/render_check.sbatch writes them. For each render: whose images it reproduces bit for bit (the sha256 in the
results.json of runs under the --recorded folders). For each pair of renders: whether they show the same scenes
(labels, viewpoint ranges and angles, items, bowl offsets) and how much the pixels differ, raw (uint8 at the render
size) and as the planners see them (--size px, values in [-1, 1]). Also writes, per pair, a picture of the test
image that differs most: both renders and the difference, scaled up so the largest difference is white.

    python scripts/compare_renders.py outputs/render_check --recorded outputs/gen_grid outputs/spread_sweep
"""

import argparse
import collections
import itertools
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.planner_common import prepare_images  # noqa: E402
from slgc.planner_data import dataset_dirname  # noqa: E402

META = ("label", "view", "azimuth", "item", "bowl_offset")
BINS = [1, 2, 3, 6, 21, 256]  # |difference| in 1/255 steps: 1, 2, 3-5, 6-20, >20


def recorded_hashes(roots):
    """{(dataset, file): {sha256: {who}}} from the results.json files under roots."""
    rec = collections.defaultdict(lambda: collections.defaultdict(set))
    for root in roots:
        for p in Path(root).glob("*/*/results.json"):
            r = json.loads(p.read_text())
            gpu = r["renderer"]["renderer"].split("/")[0].replace("NVIDIA ", "")
            for name, h in r.get("sha256", {}).items():
                rec[(r["dataset"], name)][h].add(f"{r['planner']} runs in {root} (rendered on {gpu})")
    return rec


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path)
    ap.add_argument("--recorded", nargs="*", default=[], help="output folders whose runs' image hashes to match")
    ap.add_argument("--size", type=int, default=84, help="planner input resolution")
    args = ap.parse_args()

    renders = sorted(p.parent for p in args.root.glob("*/manifest.json"))
    if not renders:
        sys.exit(f"no renders under {args.root}")
    rec = recorded_hashes(args.recorded)
    mans = {}
    for d in renders:
        man = mans[d] = json.loads((d / "manifest.json").read_text())
        c = man["config"]
        ds = dataset_dirname(c["pair"], c["centres"], c["radius"], c.get("spread_cm", 0.0))
        gl = next(iter(man["files"].values()))["renderer"]
        print(f"{d.name}: {ds}, rendered by {gl['renderer']} ({gl['version']})")
        for name, f in sorted(man["files"].items()):
            who = rec.get((ds, name), {}).get(f["sha256"], set())
            print(f"    {name} {f['sha256'][:8]}: same images as " + ("; ".join(sorted(who)) if who else "no recorded run"))

    for a, b in itertools.combinations(renders, 2):
        print(f"\n{a.name} vs {b.name}")
        if mans[a]["config"] != mans[b]["config"]:
            print("    different dataset configurations: not compared")
            continue
        for name in sorted(set(mans[a]["files"]) & set(mans[b]["files"])):
            fa, fb = np.load(a / name), np.load(b / name)
            same = all(np.array_equal(fa[k], fb[k]) for k in META if k in fa.files)
            ia, ib = fa["images"], fb["images"]
            diff = np.abs(ia.astype(np.int16) - ib.astype(np.int16))
            per_image = (diff.reshape(len(diff), -1) > 0).mean(1)
            nonzero = diff[diff > 0]
            hist = np.histogram(nonzero, bins=BINS)[0] if nonzero.size else np.zeros(len(BINS) - 1, int)
            print(f"    {name}: scenes {'same' if same else 'DIFFERENT'}; {(per_image > 0).sum()} of {len(ia)} images "
                  f"differ; {nonzero.size / diff.size:.3%} of pixel values differ (max {diff.max()}/255, mean over all "
                  f"{diff.mean():.4f}/255; differing values by 1 / 2 / 3-5 / 6-20 / >20: "
                  f"{' / '.join(map(str, hist))}); most-changed image has {per_image.max():.2%} of its values changed")
            dx = (prepare_images(ia, args.size) - prepare_images(ib, args.size)).abs()
            print(f"        as the planners see them ({args.size} px, [-1, 1]): max |diff| {dx.max():.4f}, "
                  f"rms {dx.pow(2).mean().sqrt():.6f}")
            if name == "test.npz" and nonzero.size:
                i = int(per_image.argmax())
                scaled = (diff[i] * (255.0 / diff[i].max())).astype(np.uint8)
                pic = np.concatenate([ia[i], ib[i], scaled], axis=1).repeat(3, 0).repeat(3, 1)
                out = args.root / f"diff_{a.name}_vs_{b.name}.png"
                try:
                    from PIL import Image
                    Image.fromarray(pic).save(out)
                    print(f"        picture: {out} (test image {i}: {a.name} | {b.name} | difference, scaled)")
                except Exception as e:  # diagnostic only
                    print(f"        (picture not written: {e})")


if __name__ == "__main__":
    main()
