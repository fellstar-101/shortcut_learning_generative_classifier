#!/usr/bin/env bash
# Create .venv (Python 3.10) with the simulator stack, using uv (no conda needed).
#   bash setup/setup_venv.sh           simulator stack (requirements-sim.txt)
#   bash setup/setup_venv.sh --train   also PyTorch (requirements-train.txt), about 4.4 GB more
# Safe to re-run: it adds what is missing. Python 3.10 because the pinned stack is tested on it, and because PyTorch
# builds for CUDA 12.8+ (needed on beehive's Blackwell nodes) do not exist for Python 3.8.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
REQS=(-r requirements-sim.txt)
case "${1:-}" in
    "") ;;
    --train) REQS+=(-r requirements-train.txt) ;;
    *) echo "unknown option: $1 (use --train or nothing)"; exit 1 ;;
esac
[ -d .venv ] || uv venv -p 3.10 .venv
# --link-mode=copy: home is on NFS, where uv cannot hard-link from its temporary cache.
uv pip install --no-cache --link-mode=copy --python .venv/bin/python "${REQS[@]}"
echo "Done. Activate with: source .venv/bin/activate"
