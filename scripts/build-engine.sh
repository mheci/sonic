#!/usr/bin/env bash
set -euo pipefail

BUILD_DIR="${1:-build}"
CUDA_ARCH="${CUDA_ARCH:-89}"
ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

cmake -S "$ROOT_DIR" -B "$ROOT_DIR/$BUILD_DIR" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES="$CUDA_ARCH"
cmake --build "$ROOT_DIR/$BUILD_DIR" --parallel
