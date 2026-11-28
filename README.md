# Orthogonal Matching Pursuit (OMP) - Multi-Implementation Project

High-performance implementations of the Orthogonal Matching Pursuit algorithm in **CUDA**, **C**, and **Python**, with comprehensive benchmarking and verification.

## Project Structure

```
memoire/
├── benchmarks/          # Performance comparison scripts
│   ├── OMP_QR_comparison.py         # Main CUDA vs C vs Python benchmark
│   ├── plot_cuda_performance.py     # Visualization generator
│   └── ...                          # Additional benchmark scripts
├── tests/               # Test and verification scripts
│   ├── test_cuda_qr.py              # Quick CUDA validation
│   └── verify_cuda_correctness.py   # Comprehensive correctness check
├── wrappers/            # Python interfaces to C/CUDA implementations
│   ├── omp_qr_cuda_python.py        # CUDA wrapper
│   ├── omp_qr_c_python.py           # C wrapper
│   └── omp_naive_c_python.py        # Naive C wrapper
├── OMP_python_implementation/       # Pure Python implementations
│   ├── OMP_QR.py                    # QR-based OMP (optimized)
│   ├── naive_OMP.py                 # Naive OMP
│   └── ...                          # Other variants
├── C_implementation/    # C implementations  
│   ├── OMP_QR.c                     # QR-based OMP with OpenMP
│   └── OMP_naive.c                  # Naive OMP
├── Cuda_implementation/ # CUDA implementations
│   ├── OMP_QR_cuda.cu               # QR-based OMP (GPU-optimized)
│   └── naive_OMP_cuda.cu            # Naive OMP (GPU)
├── ctypes/              # Compiled shared libraries (.so files)
├── docs/                # Documentation and benchmark reports
├── results/             # Generated plots and results
└── Makefile             # Build system

```

## Quick Start

### 1. Compile Implementations

```bash
make
```

This compiles all C and CUDA implementations into shared libraries in `ctypes/`.

### 2. Run Tests

```bash
# Quick validation
python3 tests/test_cuda_qr.py

# Full verification (CUDA vs C vs Python)
python3 tests/verify_cuda_correctness.py
```

### 3. Run Benchmarks

```bash
# Performance comparison (takes ~2 minutes)
python3 benchmarks/OMP_QR_comparison.py

# Generate visualization plots
python3 benchmarks/plot_cuda_performance.py
```

## Performance Summary

**CUDA OMP QR Speedup vs C (OpenMP)**:

| Problem Size | CUDA Time | C Time | Speedup |
|--------------|-----------|--------|---------|
| 500×1K       | 5.3 ms    | 12.1 ms | **2.3×** |
| 2K×5K        | 41.8 ms   | 103.4 ms | **2.5×** |
| 3K×8K        | 112.9 ms  | 474.4 ms | **4.2×** |
| 5K×10K       | 225.4 ms  | 1159.5 ms | **5.1×** |

See `docs/HIGH_DIMENSION_BENCHMARK.md` for detailed analysis.

## Implementations

### CUDA (GPU)
- **QR-based**: `Cuda_implementation/OMP_QR_cuda.cu` - Incremental Gram-Schmidt, optimized for large matrices
- **Naive**: `Cuda_implementation/naive_OMP_cuda.cu` - Explicit residual computation
- **Best for**: m×n ≥ 3000×8000, batch processing

### C (OpenMP)
- **QR-based**: `C_implementation/OMP_QR.c` - CPU-optimized with OpenMP parallelization
- **Naive**: `C_implementation/OMP_naive.c` - BLAS/LAPACK
- **Best for**: Medium problems (500×2000), no GPU available

### Python (NumPy)
- **QR-based**: `OMP_python_implementation/OMP_QR.py` - Clean reference implementation
- **Variants**: OMMP, OMPMMV, OMP_Cholesky, OMP_MIL
- **Best for**: Small problems (< 1000×2000), research, prototyping

## Algorithm Comparison

### QR-based OMP (Recommended)
- ✅ **Faster**: Incremental QR factorization, no explicit residual
- ✅ **More stable**: Gram-Schmidt orthogonalization
- ✅ **Efficient updates**: Correlation update using last Q column
- 📝 See: `OMP_QR_cuda.cu`, `OMP_QR.c`, `OMP_QR.py`

### Naive OMP
- ❌ Slower: Explicit residual computation every iteration
- ❌ Less stable: Residual cancellation errors
- ❌ More operations: Full least squares solve each time
- 📝 See: `naive_OMP_cuda.cu`, `OMP_naive.c`, `naive_OMP.py`

## Key Features

### CUDA Implementation
✓ Uses cuBLAS for matrix operations  
✓ Custom kernels for column norms and normalization  
✓ Minimal CPU-GPU transfers  
✓ Numerically identical to C/Python (verified to machine precision)

### Verification
✓ Comprehensive correctness tests  
✓ Support sets match exactly  
✓ Coefficients match to ~10⁻¹⁵  
✓ 100% support recovery on test problems

### Benchmarking
✓ Controlled iteration counts (max_iter = 3×k)  
✓ Multiple problem sizes  
✓ Statistical analysis (mean, std dev)  
✓ Automated plot generation

## Usage Examples

### CUDA
```python
from wrappers.omp_qr_cuda_python import omp_qr_cuda
import numpy as np

A = np.random.randn(1000, 2000)
A = A / np.linalg.norm(A, axis=0)
b = np.random.randn(1000)

x_s, support, k, residual = omp_qr_cuda(A, b, epsilon=1e-3)
```

### C
```python
from wrappers.omp_qr_c_python import omp_qr_c

x_s, support, k, residual = omp_qr_c(A, b, epsilon=1e-3)
```

### Python
```python
from OMP_python_implementation.OMP_QR import omp_qr_python

x_s, support, k, residual = omp_qr_python(A, b, epsilon=1e-3)
```

## Requirements

### Compilation
- GCC with OpenMP support
- NVIDIA CUDA Toolkit (nvcc)
- BLAS/LAPACK libraries (OpenBLAS, MKL)
- cuBLAS, cuSOLVER

### Python
- NumPy
- SciPy (for Python implementations)
- Matplotlib (for plotting)

## Documentation

- `docs/CUDA_RESULTS_SUMMARY.md` - Quick reference and results
- `docs/HIGH_DIMENSION_BENCHMARK.md` - Detailed benchmark analysis  
- `docs/CUDA_QR_SUMMARY.md` - Implementation details
- `docs/BENCHMARK_RESULTS.md` - Performance comparison
- `Cuda_implementation/README_OMP_QR.md` - CUDA-specific documentation

## Testing

All implementations verified to produce identical results:
```bash
$ python3 tests/verify_cuda_correctness.py
✓✓✓ ALL TESTS PASSED ✓✓✓

All three implementations (CUDA, C, Python) produce:
  ✓ Identical support sets
  ✓ Identical coefficients (within numerical precision)
  ✓ Identical residuals
  ✓ Identical reconstruction errors
```

## Contributing

When adding new implementations or tests:
1. Place implementation in appropriate directory (`C_implementation/`, `Cuda_implementation/`, `OMP_python_implementation/`)
2. Add wrapper to `wrappers/` if needed
3. Add tests to `tests/`
4. Add benchmarks to `benchmarks/`
5. Update this README and relevant documentation

## License

[Your license here]

## References

- Pati et al. "Orthogonal Matching Pursuit: Recursive Function Approximation with Applications to Wavelet Decomposition" (1993)
- Björck "Numerical Methods for Least Squares Problems" (1996)

## Authors

[Your name/info here]

---

**Status**: ✅ Tested and verified  
**Last Updated**: February 19, 2026
