#!/usr/bin/env bash
# Reproduces results/SMV_vs_MMV/L_{4,8,16,32}: single-vector OMP (QR) applied L times
# versus the joint MMV solvers, pure Python/NumPy (no build needed).
set -euo pipefail
cd "$(dirname "$0")/.."

for L in 4 8 16 32; do
  echo "Starting L=${L}"
  python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
    --m 256 --n 1024 --max-sparsity 128 --num-vectors "${L}" \
    --trials 100 --submatrix-number 4 --results-dir results --seed 42
done
echo "All runs finished"
