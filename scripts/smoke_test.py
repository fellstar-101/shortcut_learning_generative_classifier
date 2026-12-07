"""Check that the simulator stack works on this machine: run this first after setup.

1. Replays two stored demos with the fixes in src/slgc/libero_scene.py and checks that our
   renders match the stored images (mean difference should be about 1/255 per pixel).
2. Measures rendering speed.
3. Saves a grid of first frames at several camera azimuths and table colours.

Example:
    python scripts/smoke_test.py            # downloads task 1 (0.5 GB) if it is missing
    MUJOCO_GL=osmesa python scripts/smoke_test.py   # CPU rendering, on machines without a GPU
"""
import argparse
import os
import sys
import time
from pathlib import Path

import h5py
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slgc.libero_scene import REPO_ROOT, LiberoScene, dataset_filename, download_task, load_demo  # noqa: E402

MAX_MEAN_ERR = 2.0  # out of 255; we measured ~0.9 (OSMesa vs. the dataset's renderer)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task", type=int, default=1)
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "libero")
    p.add_argument("--out", type=Path, default=REPO_ROOT / "outputs" / "smoke_test")
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    path = args.data_dir / dataset_filename(args.task)
    if not path.exists():
        print(f"downloading {path.name} ...", flush=True)
        path = download_task(args.task, args.data_dir)

    print(f"MUJOCO_GL={os.environ.get('MUJOCO_GL', '(unset: robosuite default, EGL on Linux)')}")
    t0 = time.time()
    scene = LiberoScene(args.task, size=128)
    print(f"environment built in {time.time() - t0:.1f}s")

    ok = True
    with h5py.File(path, "r") as f:
        for key in ["demo_0", "demo_1"]:
            demo = load_demo(f, key)
            scene.load_layout(demo["model_file"])
            t0 = time.time()
            renders = np.stack([scene.render_state(s, hide_distractors=False) for s in demo["states"]]).astype(int)
            fps = len(renders) / (time.time() - t0)
            stored = demo["stored_agentview"][:, ::-1].astype(int)  # make upright
            # stored image t shows the scene after action t, i.e. state t+1
            err = np.abs(stored[:-1] - renders[1:]).mean(axis=(1, 2, 3))
            passed = err.mean() < MAX_MEAN_ERR
            ok &= passed
            print(f"{key}: {len(renders)} steps, {fps:.1f} frames/s; |render - stored| mean {err.mean():.2f}, "
                  f"max {err.max():.2f} (out of 255) -> {'OK' if passed else 'FAIL'}")

        demo = load_demo(f, "demo_0")
        scene.load_layout(demo["model_file"])
        rows = []
        for color in [None, (1.0, 0.85, 0.2, 1.0), (0.25, 0.45, 0.9, 1.0)]:
            scene.set_table_color(color)
            row = []
            for az in [-10, 0, 30, 60, 90]:
                scene.set_camera_azimuth(az)
                row.append(scene.render_state(demo["states"][0]))
            rows.append(np.concatenate(row, axis=1))
        scene.set_table_color(None)
        scene.set_camera_azimuth(0)
    grid = np.concatenate(rows, axis=0)
    Image.fromarray(grid.astype(np.uint8)).save(args.out / "first_frames.png")
    print(f"saved {args.out / 'first_frames.png'} (rows: wood/yellow/blue table; columns: azimuth -10, 0, 30, 60, 90 deg)")
    scene.close()
    print("SMOKE TEST", "PASSED" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
