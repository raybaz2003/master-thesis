# Benchmarks Directory

Performance comparison and benchmarking scripts for OMP implementations.

## Main Benchmark Scripts

### OMP QR Variant

#### `OMP_QR_comparison.py`
Comprehensive comparison of CUDA, C, and Python OMP QR implementations.
- Tests multiple problem sizes with controlled iterations
- Measures execution time, speedup, and accuracy
- **Usage**: `python3 benchmarks/OMP_QR_comparison.py`
- **Output**: Terminal results + summary tables

**Tests run**:
- 500×1000, k=10 (30 iterations)
- 1000×2000, k=15 (45 iterations)
- 2000×5000, k=20 (60 iterations)
- 3000×8000, k=25 (75 iterations, skip Python)
- 5000×10000, k=30 (90 iterations, skip Python)

#### `plot_cuda_performance.py`
Generates visualization plots for QR variant from benchmark results.
- 4-panel performance analysis
- Bar chart comparison
- Speedup trend with polynomial fit
- **Usage**: `python3 benchmarks/plot_cuda_performance.py`
- **Output**: `results/cuda_qr_performance_analysis.png`, `results/cuda_qr_comparison.png`

### OMP Naive Variant

#### `OMP_naive_comparison.py`
Comprehensive comparison of CUDA, C, and Python OMP Naive implementations.
- Tests multiple problem sizes (100×200 up to 5000×10000)
- Measures execution time, speedup, and accuracy
- Shows how CUDA performance scales with problem size
- **Usage**: `python3 benchmarks/OMP_naive_comparison.py`
- **Output**: Terminal results + detailed summary tables

**Tests run**:
- 100×200, k=5 (15 iterations)
- 500×1000, k=10 (30 iterations)
- 1000×2000, k=15 (45 iterations)
- 2000×5000, k=20 (60 iterations)
- 3000×8000, k=25 (75 iterations, skip Python)
- 5000×10000, k=30 (90 iterations, skip Python)

#### `plot_naive_cuda_performance.py`
Generates comprehensive performance visualizations for Naive variant.
- Absolute performance comparison (log scale)
- CUDA speedup vs C (with crossover analysis)
- CUDA speedup vs Python
- Bar chart for largest problem where all ran
- **Usage**: `python3 benchmarks/plot_naive_cuda_performance.py`
- **Output**: `results/naive_cuda_performance.png`

## Other Benchmark Scripts

### `OMP_cuda_test.py`
Early CUDA vs C comparison test for naive OMP.

### `OMP_cuda_test_high_size.py`
High-dimensional test for CUDA implementation.

### `OMMP_test_iterations.py`
Tests OMMP (Modified OMP) with various iteration counts.

### `OMP_OMMP.py`
Comparison between OMP and OMMP algorithms.

### `OMP_OMPMMV_OMMP_OMMPMMV.py`
Comparison of various OMP variants (OMPMMV, OMMP, OMMPMMV).

### `test.py`
Additional comparison test (originally from comparison/ directory).

## Running Benchmarks

From project root:
```bash
# QR variant comparison (takes ~2 minutes)
python3 benchmarks/OMP_QR_comparison.py

# Naive variant comparison (takes ~3-5 minutes)
python3 benchmarks/OMP_naive_comparison.py

# Generate QR plots
python3 benchmarks/plot_cuda_performance.py

# Generate Naive plots  
python3 benchmarks/plot_naive_cuda_performance.py

# Run all benchmarks (takes ~10 minutes)
python3 benchmarks/OMP_QR_comparison.py && \
python3 benchmarks/OMP_naive_comparison.py
```

## Expected Results

### QR Variant
**CUDA Speedup vs C**:
- 500×1K: ~2.3× faster
- 2K×5K: ~2.5× faster
- 3K×8K: ~4.2× faster
- 5K×10K: ~5.1× faster

### Naive Variant
**CUDA vs C Performance**:
- Small (100×200): C is 15× faster (GPU overhead)
- Medium (500×1K): C is 1.8× faster
- Large (2K×5K): C is 2.1× faster  
- Very Large (5K×10K): C is 1.4× faster (CUDA catching up)

**CUDA vs Python**:
- CUDA is 2-4× faster for large problems (>1000×2000)
- Python not tested beyond 2000×5000 (too slow)

**Key Insight**: For Naive OMP, C remains faster due to algorithm's sequential nature. For QR variant, CUDA shows clear advantage at large scales.

See documentation for detailed analysis:
- `docs/HIGH_DIMENSION_BENCHMARK.md` (QR variant)
- `docs/NAIVE_CUDA_ANALYSIS.md` (Naive variant)
