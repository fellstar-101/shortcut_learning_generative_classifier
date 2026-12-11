"""Render a planner dataset (first frames from controlled viewpoints) for one task pair and viewpoint configuration.

Writes <out-root>/pair{A}-{B}_c{cA}-{cB}_r{r}[_s{s}]/ with pool_seed{s}.npz (one per seed), val.npz, test.npz and
manifest.json; see src/slgc/planner_data.py. Files that already exist are kept, so adding seeds later only renders
the new ones.

Example (task 2 from 30-40 deg, task 9 from 50-60 deg, seeds 0-2):
    python scripts/build_planner_data.py --pair 2 9 --centres 35 55 --radius 5 --seeds 0 1 2
The same with each scene's bowl moved by up to 4 cm from LIBERO's position (uniform in a disc):
    python scripts/build_planner_data.py --pair 2 9 --centres 35 55 --radius 5 --spread 4 --seeds 0 1 2

Table-colour shortcut (see src/slgc/planner_data.py): the table's colour is the cue and the azimuth a nuisance
shared by both tasks, uniform over a range of width w centred at 45 deg; writes <out-root>/pair{A}-{B}_table_w{w}[_s{s}].
Pair 2+9, w = 70 deg, bowl spread 4 cm, 5 units per pool demo (n up to 200), seeds 0-2:
    python scripts/build_planner_data.py --shortcut table --pair 2 9 --width 70 --spread 4 --seeds 0 1 2

Training and evaluation images must come from beehive GPUs (EGL). CPU rendering (MUJOCO_GL=osmesa) differs by about
1/255 per pixel and is for development only; the training script marks such results as development-only.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.libero_scene import REPO_ROOT  # noqa: E402
from slgc.planner_data import (TABLE_DRAWS, TABLE_SHADE, TEST_SEED, build_dataset, build_table_dataset,  # noqa: E402
                               dataset_dirname, table_dirname)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", type=int, nargs=2, required=True, metavar=("A", "B"), help="task numbers (1-10)")
    ap.add_argument("--shortcut", choices=("view", "table"), default="view",
                    help="the spurious cue: camera azimuth range (default) or table colour")
    ap.add_argument("--centres", type=float, nargs=2, default=None, metavar=("CA", "CB"),
                    help="view: azimuth range centres (deg) for task A and task B")
    ap.add_argument("--radius", type=float, default=5.0, help="half-width of each range (deg)")
    ap.add_argument("--spread", type=float, default=0.0,
                    help="radius s (cm) of the disc each scene's bowl is moved within (0 = LIBERO's positions)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--views", type=int, default=4, help="views per training demo (Xing et al.: 4)")
    ap.add_argument("--val-views", type=int, default=8, help="views per validation demo and range")
    ap.add_argument("--test-views", type=int, default=8, help="views per test scene and range")
    ap.add_argument("--test-scenes", type=int, default=50, help="test scenes per task (LIBERO start states, max 50)")
    ap.add_argument("--width", type=float, default=None, help="table: width w (deg) of the shared azimuth range")
    ap.add_argument("--draws", type=int, default=TABLE_DRAWS,
                    help="table: units per pool demo (n up to 40 x draws); a non-default value adds _d<draws> to the folder")
    ap.add_argument("--val-draws", type=int, default=8, help="table: units per validation demo")
    ap.add_argument("--test-draws", type=int, default=8, help="table: units per test scene")
    ap.add_argument("--shade", type=float, default=TABLE_SHADE, help="table: half-width of the shade offset")
    ap.add_argument("--test-seed", type=int, default=TEST_SEED, help="table: seed of the test draws (fresh test set)")
    ap.add_argument("--size", type=int, default=128, help="render resolution (square)")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "outputs" / "planner_data")
    ap.add_argument("--libero-data", type=Path, default=None, help="LIBERO dataset folder (default data/libero)")
    ap.add_argument("--workers", type=int, default=1, help="2 renders the two tasks in parallel processes")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    log = lambda s: print(s, flush=True)  # noqa: E731
    t0 = time.time()
    if args.shortcut == "view":
        if args.centres is None:
            ap.error("--centres is required with --shortcut view")
        out = args.out_root / dataset_dirname(args.pair, args.centres, args.radius, args.spread)
        build_dataset(out, args.pair, args.centres, args.radius, args.seeds, spread_cm=args.spread, size=args.size,
                      views=args.views,
                      val_views=args.val_views, test_views=args.test_views, test_scenes=args.test_scenes,
                      libero_data=args.libero_data, workers=args.workers, overwrite=args.overwrite, log=log)
    else:
        if args.width is None:
            ap.error("--width is required with --shortcut table")
        out = args.out_root / table_dirname(args.pair, args.width, args.spread, args.test_seed, args.draws)
        build_table_dataset(out, args.pair, args.width, args.seeds, spread_cm=args.spread, size=args.size,
                            draws=args.draws, val_draws=args.val_draws, test_draws=args.test_draws,
                            test_scenes=args.test_scenes, test_seed=args.test_seed, shade=args.shade,
                            libero_data=args.libero_data, workers=args.workers, overwrite=args.overwrite, log=log)
    print(f"done in {time.time() - t0:.0f}s: {out}")


if __name__ == "__main__":
    main()
