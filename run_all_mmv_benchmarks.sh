#!/bin/bash

echo "Starting benchmarks at $(date)"
nvidia-smi

echo "=== BENCH 1 ==="
python3 -u benchmarks/OMMP_family_comparison_ctypes.py --ctypes-dir build

echo "=== NEXT BENCH ==="
nvidia-smi

echo "=== BENCH 2 ==="
python3 -u benchmarks/OMMP_family_comparison_cuda_ctypes.py --ctypes-dir build

echo "=== NEXT BENCH ==="
nvidia-smi

echo "=== BENCH 3 ==="
python3 -u benchmarks/OMMP_family_cpu_vs_cuda_time_ctypes.py --ctypes-dir build