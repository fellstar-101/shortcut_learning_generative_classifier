"""Render a mug-vs-bowl planner dataset (procedural mugs and bowls, table-colour cue); see src/slgc/mugbowl.py.

Writes <out-root>/mugbowl_<distractor>[_t<n-test>][_test<test-seed>]/ with pool_seed{s}.npz (one per seed), val.npz,
test.npz, *_objects.json and manifest.json. Files that already exist are kept, so adding seeds later only renders the
new ones.

Example (pool seeds 0-2, default validation and test sets):
    python scripts/build_mugbowl_data.py --seeds 0 1 2
A fresh, larger test set (200 units per class, test seed 30000), written to mugbowl_butter_t200_test30000:
    python scripts/build_mugbowl_data.py --seeds 3 4 5 --n-test 200 --test-seed 30000

Training and evaluation images must come from beehive GPUs (EGL). CPU rendering (MUJOCO_GL=osmesa) is for
development only; the training scripts mark such results as development-only.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from slgc.libero_scene import REPO_ROOT  # noqa: E402
from slgc.mugbowl import DISTRACTOR, N_POOL, N_TEST, N_VAL, build_mugbowl_dataset, mugbowl_dirname  # noqa: E402
from slgc.planner_data import TEST_SEED  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="pool seeds (one training-set draw each)")
    ap.add_argument("--n-pool", type=int, default=N_POOL, help="pool units per class (n up to this)")
    ap.add_argument("--n-val", type=int, default=N_VAL, help="validation units per class")
    ap.add_argument("--n-test", type=int, default=N_TEST,
                    help="test units per class; a non-default value adds _t<n-test> to the folder")
    ap.add_argument("--test-seed", type=int, default=TEST_SEED,
                    help="seed of the test units (fresh test set); a non-default value adds _test<seed> to the folder")
    ap.add_argument("--distractor", default=DISTRACTOR, help="LIBERO-Object item in the stove's place")
    ap.add_argument("--size", type=int, default=128, help="render resolution (square)")
    ap.add_argument("--out-root", type=Path, default=REPO_ROOT / "outputs" / "planner_data")
    ap.add_argument("--work-dir", type=Path, default=None,
                    help="scratch folder for generated meshes and textures (default: <dataset>/.work)")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    t0 = time.time()
    out = args.out_root / mugbowl_dirname(args.distractor, args.n_test, args.test_seed)
    build_mugbowl_dataset(out, args.seeds, n_pool=args.n_pool, n_val=args.n_val, n_test=args.n_test,
                          test_seed=args.test_seed, size=args.size, distractor=args.distractor,
                          work_dir=args.work_dir, overwrite=args.overwrite, log=lambda s: print(s, flush=True))
    print(f"done in {time.time() - t0:.0f}s: {out}")


if __name__ == "__main__":
    main()
