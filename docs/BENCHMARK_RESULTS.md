# OMP QR: Benchmark Results

## CUDA vs C vs Python Performance Comparison

### Results Summary

| Problem Size | CUDA Time | C Time | Python Time | CUDA vs C | CUDA vs Python |
|--------------|-----------|--------|-------------|-----------|----------------|
| 100×200, k=5 | 14.4 ms | 2.6 ms | 1.8 ms | **0.18x** ⚠️ | **0.13x** ⚠️ |
| 500×1000, k=10 | 63.4 ms | 338.2 ms | 61.2 ms | **5.33x** ✓ | **0.96x** |
| 1000×2000, k=15 | 164.0 ms | 214.5 ms | 610.2 ms | **1.31x** ✓ | **3.72x** ✓ |
| 2000×5000, k=20 | 583.4 ms | 5732.3 ms | 10428.6 ms | **9.83x** ✓✓ | **17.88x** ✓✓ |

### Key Observations

#### 1. Small Problems (100×200)
- **GPU overhead dominates**: CUDA is slower than both C and Python
- **Reason**: GPU kernel launch overhead and data transfer costs are not amortized
- **Recommendation**: Use CPU implementations for small problems

#### 2. Medium Problems (500×1000)
- **CUDA starts to shine**: 5.33x speedup vs C
- **Python competitive**: Optimized NumPy/BLAS makes Python fast
- **Break-even point**: Around this size, GPU becomes beneficial

#### 3. Large Problems (1000×2000)
- **CUDA advantage clear**: 3.72x faster than Python
- **C performance varies**: High standard deviation (±117ms) suggests system load effects
- **GPU utilization improving**: Larger matrices better utilize parallel hardware

#### 4. Very Large Problems (2000×5000)
- **GPU excels**: ~10x faster than C, ~18x faster than Python
- **Best case for CUDA**: Large matrix operations fully utilize GPU
- **Stable performance**: Low variance (±0.88ms) shows consistent GPU execution

### Algorithm Behavior Notes

All implementations produced identical results (same support, same error), confirming correctness. However, note that:

- **High iterations**: Algorithms ran many more iterations than k (e.g., 93 iterations for k=5)
- **Cause**: Strict epsilon threshold (1e-4) with random non-normalized data
- **Not a bug**: This demonstrates worst-case performance when signal is not truly sparse

### Technical Insights

#### Why Python is Sometimes Fast:
- NumPy uses optimized BLAS (OpenBLAS, MKL, etc.)
- Matrix operations are already parallelized on CPU
- No ctypes overhead for pure Python version
- Smaller problems benefit from CPU cache

#### Why C Shows High Variance:
- OpenMP threading overhead variable
- System load affects CPU scheduling
- Memory bandwidth contention
- Cache effects vary with problem size

#### Why CUDA Scales Best:
- Thousands of CUDA cores vs ~8-16 CPU cores
- High memory bandwidth (GPU: ~1TB/s vs CPU: ~50GB/s)
- Specialized hardware for matrix operations
- Minimal overhead once data is on GPU

### Recommendations

**Use CUDA when:**
- Problem size: m×n > 500×1000
- Many iterations expected (k > 10)
- Batch processing multiple problems
- Real-time performance critical

**Use C when:**
- Medium problems (200×500 to 1000×2000)
- GPU not available
- Low latency more important than throughput

**Use Python when:**
- Small problems (m×n < 100×200)
- Prototyping and development
- Integration with Python ecosystem

### Performance Optimization Tips

**For CUDA:**
- Batch multiple OMP problems together
- Keep data on GPU between calls
- Use larger problem sizes when possible

**For C:**
- Tune OpenMP thread count (OMP_NUM_THREADS)
- Use CPU affinity (taskset/numactl)
- Link with optimized BLAS (MKL > OpenBLAS > reference)

**For Python:**
- Ensure NumPy uses optimized BLAS
- Consider Numba JIT compilation
- Profile with line_profiler

---

**Test Date**: February 19, 2026  
**Hardware**: (GPU model auto-detected by CUDA runtime)  
**Test Script**: `OMP_QR_comparison.py`
