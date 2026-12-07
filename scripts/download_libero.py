"""Download LIBERO-Spatial demo files from Hugging Face.

Example (the three candidate tasks, about 1.9 GB):
    python scripts/download_libero.py --tasks 2 6 9
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from slgc.libero_scene import REPO_ROOT, download_task, task_name  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tasks", type=int, nargs="+", default=list(range(1, 11)), help="task numbers 1-10 (default: all, 6.2 GB)")
    p.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "libero")
    args = p.parse_args()
    for t in args.tasks:
        print(f"[{t}] {task_name(t)}", flush=True)
        print("     ->", download_task(t, args.data_dir), flush=True)


if __name__ == "__main__":
    main()
