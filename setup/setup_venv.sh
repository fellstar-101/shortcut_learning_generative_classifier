#!/usr/bin/env bash
# Create .venv (Python 3.10) with the simulator stack, using uv (no conda needed).
# Python 3.10 because the pinned stack is tested on it, and because PyTorch builds for
# CUDA 12.8+ (needed on beehive's Blackwell nodes) do not exist for Python 3.8.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v uv >/dev/null || { echo "uv not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh"; exit 1; }
[ -d .venv ] || uv venv -p 3.10 .venv
uv pip install --no-cache --python .venv/bin/python -r requirements-sim.txt
echo "Done. Activate with: source .venv/bin/activate"
