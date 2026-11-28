#!/usr/bin/env bash
# Runs the three MMV ctypes benchmarks (CPU family, CUDA family, CPU vs CUDA timing).
# Requires the shared libraries built with `make` (CPU + CUDA) and an NVIDIA GPU.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "Starting MMV benchmarks at $(date)"
nvidia-smi || true

echo "=== 1/3: MMV family on CPU (C) ==="
python3 -u benchmarks/OMMP_family_comparison_ctypes.py --ctypes-dir build

echo "=== 2/3: MMV family on GPU (CUDA) ==="
python3 -u benchmarks/OMMP_family_comparison_cuda_ctypes.py --ctypes-dir build

echo "=== 3/3: CPU vs CUDA timing ==="
python3 -u benchmarks/OMMP_family_cpu_vs_cuda_time_ctypes.py --ctypes-dir build

echo "Finished at $(date)"
