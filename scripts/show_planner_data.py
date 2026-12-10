"""Contact sheet of a planner dataset: training images (for given n, m) and test images, per (task, range) cell.

Shows the images exactly as the planners get them (resized to --input-size by the shared preparation code).
Each row is one cell: a task's scenes seen from one task's range (table-colour datasets: with one task's table colour).
Captions give the demo/scene index (table-colour datasets: the unit) and azimuth.

    python scripts/show_planner_data.py --data outputs/planner_data/pair2-9_c35-55_r5 --seed 0 --n 40 --m 4
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.planner_common import load_run_data, prepare_images  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--m", type=int, default=0)
    ap.add_argument("--per-row", type=int, default=8)
    ap.add_argument("--input-size", type=int, default=84)
    ap.add_argument("--scale", type=int, default=2, help="pixel magnification in the sheet")
    ap.add_argument("--out", type=Path, default=None, help="default: <data>/sheet_seed{s}_n{n}_m{m}.png")
    args = ap.parse_args()

    train, _, test, info = load_run_data(args.data, args.seed, args.n, args.m)
    a, b = info["pair"]
    tasks = (a, b)
    tile = args.input_size * args.scale
    cap_h, label_w = 14, 260
    rng = np.random.default_rng(0)

    rows = []  # (row label, list of (image, caption))
    for split, d in (("train", train), ("test", test)):
        for lab in (0, 1):
            for v in (0, 1):
                idx = np.flatnonzero((d["label"] == lab) & (d["view"] == v))
                kind = "majority" if lab == v else "CONFLICT"
                cue = "colour" if info.get("shortcut") == "table" else "range"
                name = f"{split}: task {tasks[lab]} in task {tasks[v]}'s {cue} ({kind}), {len(idx)} images"
                pick = np.sort(rng.choice(idx, size=min(args.per_row, len(idx)), replace=False)) if len(idx) else []
                imgs = prepare_images(d["images"][pick], args.input_size).add(1).mul(127.5).round().byte()
                imgs = imgs.permute(0, 2, 3, 1).numpy() if len(pick) else []
                rows.append((name, [(im, f"#{d['item'][i]} {d['azimuth'][i]:.1f}°") for im, i in zip(imgs, pick)]))

    sheet = Image.new("RGB", (label_w + args.per_row * tile, len(rows) * (tile + cap_h) + 20), "white")
    draw = ImageDraw.Draw(sheet)
    draw.text((4, 4), f"{info['dataset']}  seed {args.seed}  n={args.n}  m={args.m}  rho={info['rho']:.3f}  "
                      f"input {args.input_size}px  renderer: {info['renderer']['renderer']}", fill="black")
    for r, (name, items) in enumerate(rows):
        y = 20 + r * (tile + cap_h)
        draw.text((4, y + tile // 2), name, fill="red" if "CONFLICT" in name else "black")
        for c, (im, cap) in enumerate(items):
            x = label_w + c * tile
            sheet.paste(Image.fromarray(im).resize((tile, tile), Image.NEAREST), (x, y))
            draw.text((x + 2, y + tile), cap, fill="black")
    out = args.out or args.data / f"sheet_seed{args.seed}_n{args.n}_m{args.m}.png"
    sheet.save(out)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
