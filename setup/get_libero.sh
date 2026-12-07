#!/usr/bin/env bash
# Clone LIBERO at the commit we tested into third_party/LIBERO (ignored by git).
# LIBERO is used from this clone via sys.path (see src/slgc/libero_scene.py); its
# `pip install -e .` does not produce an importable package.
set -euo pipefail
cd "$(dirname "$0")/.."
COMMIT=8f1084e3132a39270c3a13ebe37270a43ece2a01
DEST=third_party/LIBERO
if [ ! -d "$DEST/.git" ]; then
  git clone --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git "$DEST"
fi
if [ "$(git -C "$DEST" rev-parse HEAD)" != "$COMMIT" ]; then
  git -C "$DEST" fetch --depth 1 origin "$COMMIT"
  git -C "$DEST" checkout -q "$COMMIT"
fi
echo "LIBERO ready at $DEST ($(git -C "$DEST" rev-parse --short HEAD))"
