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

# robosuite 1.4.0 opens a log file at the fixed path /tmp/robosuite.log when imported (FILE_LOGGING_LEVEL = "DEBUG" in
# its macros.py). On shared nodes another user's file is often already there, and the import fails with
# PermissionError. A macros_private.py does not help: robosuite/utils/log_utils.py reads robosuite.macros directly.
# So switch file logging off in the installed macros.py (safe to repeat; console logging is unchanged).
MACROS=(.venv/lib/python3*/site-packages/robosuite/macros.py)
sed -i 's/^FILE_LOGGING_LEVEL = .*/FILE_LOGGING_LEVEL = None  # set by setup\/setup_venv.sh: no log file in shared \/tmp/' "${MACROS[0]}"
grep -q '^FILE_LOGGING_LEVEL = None' "${MACROS[0]}" || { echo "could not switch off robosuite file logging in ${MACROS[0]}"; exit 1; }
echo "Done. Activate with: source .venv/bin/activate"
