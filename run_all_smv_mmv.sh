#!/bin/bash

echo "Starting L=4"
python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
  --m 256 --n 1024 --max-sparsity 128 --num-vectors 4 \
  --trials 100 --submatrix-number 4 --results-dir results --seed 42

echo "Starting L=8"
python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
  --m 256 --n 1024 --max-sparsity 128 --num-vectors 8 \
  --trials 100 --submatrix-number 4 --results-dir results --seed 42

echo "Starting L=16"
python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
  --m 256 --n 1024 --max-sparsity 128 --num-vectors 16 \
  --trials 100 --submatrix-number 4 --results-dir results --seed 42

echo "Starting L=32"
python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
  --m 256 --n 1024 --max-sparsity 128 --num-vectors 32 \
  --trials 100 --submatrix-number 4 --results-dir results --seed 42

echo "All runs finished"