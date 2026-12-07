"""Show what the planner sees under candidate viewpoint ranges: ID and conflict first frames for a task pair.

Each level is given as NAME:CENTRE_A:CENTRE_B (degrees); task A's training views come from CENTRE_A +/- radius and
task B's from CENTRE_B +/- radius. For each level the figure shows, at the range edges and centre,
  task A from range A (ID), task B from range B (ID), task A from range B (conflict), task B from range A (conflict).

Example:
    MUJOCO_GL=osmesa python scripts/show_viewpoint_levels.py --pair 2 9 --levels low:35:55 mid:25:65 high:10:80
"""
import argparse
import sys
from pathlib import Path

import h5py
import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slgc.libero_scene import REPO_ROOT, LiberoScene, dataset_filename, load_demo  # noqa: E402


def first_state(task, data_dir, demo):
    with h5py.File(data_dir / dataset_filename(task), "r") as f:
        d = load_demo(f, f"demo_{demo}")
    return d["states"][0], d["model_file"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pair", type=int, nargs=2, default=[2, 9], metavar=("A", "B"))
    p.add_argument("--levels", nargs="+", default=["low:35:55", "mid:25:65", "high:10:80"])
    p.add_argument("--radius", type=float, default=5.0)
    p.add_argument("--demo", type=int, default=0)
    p.add_argument("--size", type=int, default=128)
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "libero")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "viewpoint_survey" / "levels.png")
    args = p.parse_args()
    levels = [(s.split(":")[0], float(s.split(":")[1]), float(s.split(":")[2])) for s in args.levels]
    ta, tb = args.pair
    r = args.radius

    imgs = {}
    for task in (ta, tb):
        scene = LiberoScene(task, size=args.size)
        state, xml = first_state(task, args.data_dir, args.demo)
        scene.load_layout(xml)
        for _, ca, cb in levels:
            for c in (ca, cb):
                for az in (c - r, c, c + r):
                    scene.set_camera_azimuth(az)
                    imgs[(task, az)] = scene.render_state(state)
        scene.close()

    S, pad, left, top = args.size, 2, 60, 30
    # (task, which range it is seen from: 1 = A's range, 2 = B's range)
    groups = [(ta, 1), (tb, 2), (ta, 2), (tb, 1)]
    ncol = 3 * len(groups)
    W = left + ncol * (S + pad) + (len(groups) - 1) * 10
    H = top + len(levels) * (S + pad + 14)
    canvas = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(canvas)
    for g, (task, which) in enumerate(groups):
        x0 = left + g * (3 * (S + pad) + 10)
        own = (task == ta) == (which == 1)
        d.text((x0 + 2, 2), f"task {task} from task {ta if which == 1 else tb}'s range "
                            f"({'ID' if own else 'conflict'})", fill=(0, 0, 0))
    for i, (lname, ca, cb) in enumerate(levels):
        y = top + i * (S + pad + 14)
        d.text((2, y + S // 2), f"{lname}\nd={abs(cb - ca):.0f}", fill=(0, 0, 0))
        for g, (task, which) in enumerate(groups):
            c = ca if which == 1 else cb
            x0 = left + g * (3 * (S + pad) + 10)
            for k, az in enumerate((c - r, c, c + r)):
                canvas.paste(Image.fromarray(imgs[(task, az)]), (x0 + k * (S + pad), y + 12))
                d.text((x0 + k * (S + pad) + 2, y), f"{az:+.0f}", fill=(0, 0, 0))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
