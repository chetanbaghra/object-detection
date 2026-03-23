#!/bin/bash
# ================================================================
# Run this script on your MAC (with internet) to download
# all Windows-compatible Python wheels into the packages/ folder.
# These wheels will be used for offline installation on Windows.
# ================================================================

echo "========================================================"
echo "  Downloading Windows wheels for offline installation"
echo "========================================================"

mkdir -p packages

# ── Step 1: Download PyTorch CPU-only (from PyTorch's own server) ──
# CPU-only version is much smaller (~250MB) than the GPU version
echo ""
echo "[1/2] Downloading PyTorch CPU wheels..."
pip download torch torchvision \
  --index-url https://download.pytorch.org/whl/cpu \
  --platform win_amd64 \
  --python-version 311 \
  --only-binary=:all: \
  -d packages/

# ── Step 2: Download all other packages from PyPI ──
echo ""
echo "[2/2] Downloading all other packages..."
pip download \
  opencv-python \
  numpy \
  matplotlib \
  pillow \
  ultralytics \
  tqdm \
  pyyaml \
  requests \
  scipy \
  psutil \
  py-cpuinfo \
  seaborn \
  pandas \
  --platform win_amd64 \
  --python-version 311 \
  --only-binary=:all: \
  -d packages/

echo ""
echo "========================================================"
echo "  Done! Check the packages/ folder."
echo "  Total files downloaded:"
ls packages/ | wc -l
echo "  Now push the whole project to GitHub."
echo "========================================================"
