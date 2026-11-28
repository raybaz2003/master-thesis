# Orthogonal Matching Pursuit on CPU and GPU

[![CI](https://github.com/raybaz2003/master-thesis/actions/workflows/ci.yml/badge.svg)](https://github.com/raybaz2003/master-thesis/actions/workflows/ci.yml)

Code for my Master's thesis in computer engineering (École polytechnique de Bruxelles, ULB, 2026).
It implements **Orthogonal Matching Pursuit (OMP)**, the standard greedy algorithm for sparse
recovery, and four variants for the **multiple-measurement-vector (MMV)** case, three times:

- a **NumPy reference** used to check correctness and to compare algorithms,
- a **C version** (C11, OpenMP, OpenBLAS/LAPACKE),
- a **CUDA version** (cuBLAS, cuSOLVER and custom kernels),

and benchmarks them to answer one question: **when is it worth moving OMP to a GPU?**

> I designed and built this project for my Master's thesis. An AI assistant was used only
> afterwards, in November 2026, to translate it to English, document it, add tests and CI, and
> fix a few bugs.

**Stack:** C11 · OpenMP · OpenBLAS/LAPACKE · CUDA · cuBLAS/cuSOLVER · Python 3 · NumPy/SciPy · ctypes · matplotlib · pytest · GitHub Actions

## Key results

- **Single vector, large problem (2048 × 8192):** the CUDA OMP-QR is **8.1× faster** than the C version at sparsity k = 127 (59.9 ms vs 484.2 ms), and faster from k = 3 onwards.
- **Single vector, small problems:** the GPU **loses**. At 256 × 1024 it is 3.4× slower than the CPU, at 1024 × 4096 it is 1.25× slower. Transfers and kernel launches cost more than the arithmetic they save.
- **Multiple vectors:** the CUDA versions gain at most **1.32×**, and OMMP-QR is never faster on the GPU. The cause is in the code: these versions copy the n × L correlation matrix back to the host and select atoms on the CPU at every iteration. The sliding-window variant (experimental) moves that selection to the GPU.
- **Joint recovery pays off:** with L = 16 vectors sharing a support (256 × 1024), the joint solver OMPMMV still recovers **99 %** of supports at k = 127, where single-vector OMP recovers **0 %**. At k = 63, OMMP-QR is **23× faster** than running single-vector OMP 16 times (50× with L = 32).

These results were also presented as a poster at SITB 2026, *"Tradeoffs in Implementing Orthogonal Matching Pursuit on CPUs and GPUs"*.

## The problem in one paragraph

We observe y = A x, where the dictionary A is m × n with m < n, and x has only k non-zero entries.
OMP finds those entries greedily. At each iteration it (1) correlates the residual with every
column ("atom") of A, which costs O(mn) and dominates the runtime, (2) adds the best atom to the
support, and (3) solves a least-squares problem on the selected atoms to update the residual.
In the **MMV** setting, L signals Y = A X share the same support (X is row-sparse). Using all L
vectors together makes recovery more reliable, and the batched work suits a GPU better.

## Algorithms

| Variant | Atoms added per iteration | Least-squares update | Python | C | CUDA |
|---|---|---|:-:|:-:|:-:|
| OMP (naive) | 1 | full solve each iteration (LAPACK `dgels` / cuSOLVER QR) | ✓ | ✓ | ✓ |
| OMP-QR | 1 | incremental QR (Gram–Schmidt), one triangular solve at the end | ✓ (2 variants) | ✓ | ✓ |
| OMP-Cholesky | 1 | incremental Cholesky of the Gram matrix | ✓ (2 variants) | | |
| OMP-MIL | 1 | matrix inversion lemma (biorthogonal basis) | ✓ | | |
| **OMMP** | up to L: the best atom of each residual | least squares or incremental QR | ✓ | ✓ | ✓ |
| **OMPMMV** (simultaneous OMP) | 1, chosen by the ℓ1 norm of its correlations over the L vectors | least squares or incremental QR | ✓ | ✓ | ✓ |
| **OMMPMMV** | 1 per group of vectors (the L vectors are split into G groups) | least squares or incremental QR | ✓ | ✓ | ✓ |
| Sliding-window OMMPMMV | 1 per window of w consecutive vectors, selected on the GPU | incremental QR | | | ✓ (experimental) |

The SMV implementations (QR, Cholesky, matrix inversion lemma) follow
[Sturm & Christensen, *Comparison of orthogonal matching pursuit implementations*, EUSIPCO 2012](https://ieeexplore.ieee.org/document/6333943/).

## Results

All timings are median wall-clock times over many random trials (Gaussian dictionary,
noiseless measurements, double precision) on one workstation with a multi-core CPU and an
NVIDIA GPU. Absolute numbers depend on the hardware; the ratios and crossover points are the
point. Raw CSVs and every plot are in [`results/`](results).

### 1. One vector: the GPU only wins on large problems

| Dictionary (m × n) | k = 15, C / CUDA | k = 127, C / CUDA | CUDA speedup at k = 127 |
|---|---|---|---|
| 256 × 1024 | 0.56 ms / 2.60 ms | 4.78 ms / 16.27 ms | 0.29× (GPU slower) |
| 1024 × 4096 | 4.69 ms / 6.98 ms | 24.28 ms / 30.43 ms | 0.80× (GPU slower) |
| 2048 × 8192 | 61.07 ms / 18.37 ms | 484.19 ms / 59.90 ms | **8.08×** |

Going from 1024 × 4096 to 2048 × 8192 (a 32 MiB dictionary becomes 128 MiB) makes the CPU
20× slower at k = 127, while the GPU only becomes 2× slower. The CUDA OMP-QR keeps the matrices on
the device and also selects atoms there (`cublasIdamax`), so only scalars cross the PCIe bus
during the iterations.

![SMV OMP-QR, C vs CUDA, m = 2048, n = 8192](results/C_vs_Cuda/SMV/m2048_n8192/SMV_OMP_QR_cpu_vs_cuda_time.png)

### 2. Several vectors: the GPU gain is small, and the code shows why

CUDA speedup over C (C time / CUDA time) at k = 127:

| Dictionary (m × n) | OMMP-QR | OMPMMV-QR | OMMPMMV-QR |
|---|---|---|---|
| 256 × 512 | 0.12× | 0.26× | 0.18× |
| 1024 × 4096 | 0.57× | 1.23× | 1.02× |
| 2048 × 8192 | 0.83× | 1.23× (max 1.32×) | 1.16× |

Unlike the single-vector version, the MMV CUDA kernels copy the whole n × L correlation matrix to
the host and pick the atoms on the CPU at every iteration. That transfer and synchronisation
cap the speedup, and OMMP, which does few but cheap iterations, never recovers the cost. The
sliding-window variant ([`sliding_windows_hybrid.cu`](Cuda_implementation/sliding_windows_hybrid.cu))
selects atoms with a tiled GPU reduction and copies back only one winner per window. It compiles
and has a benchmark script, but it has not been benchmarked yet.

![MMV, CUDA speedup over C, m = 2048, n = 8192](results/C_vs_Cuda/m2048_n8192/MMV_cpu_vs_cuda_speedup.png)

### 3. Joint recovery beats solving vectors one by one

Python reference, m = 256, n = 1024, 100 trials per point, seed 42. The baseline runs OMP-QR on
one vector and multiplies its time by L (`SMV_QR_scaled`). Recovery means the exact support was found.

| L | Support recovery at k = 63: SMV / OMMP-QR / OMPMMV-QR / OMMPMMV-QR | Recovery at k = 127: SMV / OMPMMV-QR | Speedup over SMV at k = 63: OMMP-QR / OMPMMV-QR / OMMPMMV-QR |
|---|---|---|---|
| 4 | 0.71 / 0.91 / 0.99 / 0.70 | 0.00 / 0.26 | 2.6× / 0.85× / 2.5× |
| 8 | 0.69 / 0.96 / 1.00 / 0.90 | 0.00 / 0.98 | 8.9× / 1.9× / 3.1× |
| 16 | 0.66 / 0.99 / 1.00 / 0.99 | 0.00 / 0.99 | 23.3× / 3.4× / 7.1× |
| 32 | 0.79 / 0.97 / 1.00 / 1.00 | 0.00 / 1.00 | 50.0× / 5.7× / 14.5× |

OMPMMV is the most reliable, OMMP the fastest (it adds up to L atoms per iteration, so it needs
far fewer iterations), and OMMPMMV sits in between, with the number of groups as the knob.

![SMV vs MMV support recovery, L = 16](results/SMV_vs_MMV/L_16/smv_vs_mmv_qr_recovery_L16.png)

## Repository layout

```
C_implementation/          C11 + OpenMP + OpenBLAS/LAPACKE, one shared library per variant
  omp_mmv_common.h           shared helpers: correlations, least squares, incremental QR
Cuda_implementation/       CUDA versions (cuBLAS/cuSOLVER + custom kernels)
  omp_mmv_cuda_common.cuh    shared kernels: column norms, residual energies, masking
  sliding_windows_hybrid.cu  experimental GPU-side selection over sliding windows
OMP_python_implementation/ NumPy reference implementations (all variants)
benchmarks/                benchmark scripts (Python + ctypes) and run_*.sh drivers
results/                   CSVs and plots from the thesis runs
tests/                     pytest suite (Python reference, C/CUDA libraries vs Python)
Makefile                   builds build/lib<Variant>.so and build/lib<Variant>_cuda.so
```

## Build and run

Requirements: GCC with OpenMP, OpenBLAS and LAPACKE, Python 3.9+, and for the GPU part the
CUDA toolkit and an NVIDIA GPU.

```bash
# Ubuntu / Debian
sudo apt install build-essential libopenblas-dev liblapacke-dev
python3 -m pip install -r requirements.txt pytest

make cpu                    # C libraries   -> build/libOMP_QR.so, build/libOMPMMV.so, ...
make cuda CUDA_ARCH="-gencode arch=compute_61,code=sm_61"   # CUDA libraries (set your GPU's arch)
make hybrid                 # sliding-window CUDA variant only
make list                   # show every source -> library
```

### Use the Python reference

```python
import numpy as np
from OMP_python_implementation.OMP_QR import OMP_QR_1
from OMP_python_implementation.OMPMMV_QR import OMPMMV

rng = np.random.default_rng(0)
m, n, k, L = 128, 512, 10, 8
A = rng.standard_normal((m, n))
support = rng.choice(n, k, replace=False)
X = np.zeros((n, L)); X[support] = rng.standard_normal((k, L))
B = A @ X

# One vector (b must be a column, shape (m, 1))
omp = OMP_QR_1(A, B[:, :1], eps_0=1e-6, support_size=k)
x_hat = omp.Run()                      # shape (n, 1)

# All L vectors at once, one shared support
mmv = OMPMMV(A, B, eps_0=1e-6, support_size=k)
X_hat = mmv.Run()                      # shape (n, L)
```

### Call the C or CUDA libraries

Every library exports one function that takes column-major `double` arrays and returns a
heap-allocated struct with the layout `{double* x_s; int* support; int k; double residual;}`
(free it and its two arrays with `free`). For example:

```c
OMP_Result*        omp_qr_function(double* A, double* b, int m, int n, double epsilon, int max_iterations);
OMPMMV_QR_Result*  ompmmv_qr_function(double* A, double* B, int m, int n, int L, double epsilon, int max_iterations);
OMMPMMV_QR_Result* ommpmmv_qr_function(double* A, double* B, int m, int n, int L, int submatrix_number, double epsilon, int max_iterations);
```

The CUDA libraries use the same signatures (MMV function names end in `_cuda_function`).
[`tests/test_shared_libraries.py`](tests/test_shared_libraries.py) shows how to call all of them
from Python with ctypes.

### Reproduce the benchmarks

```bash
# Python only, no build needed (results/SMV_vs_MMV/L_*)
benchmarks/run_smv_vs_mmv.sh

# Single vector, C vs CUDA (results/C_vs_Cuda/SMV/m*_n*)
python3 benchmarks/SMV_OMP_QR_cpu_vs_cuda_time_ctypes.py --m 2048 --n 8192 --ctypes-dir build

# MMV family on CPU, on GPU, and CPU vs GPU timing (needs make cpu + make cuda)
benchmarks/run_mmv_cpu_vs_cuda.sh

# Python only: SMV variants, and the six MMV variants
python3 benchmarks/OMP_smv_family_comparison_python.py --m 256 --n 1024 --max-sparsity 40
python3 benchmarks/OMMP_family_comparison.py --m 256 --n 1024 --max-sparsity 128 --num-vectors 16
```

Every script takes `--m`, `--n`, `--max-sparsity`, `--trials`, `--seed` and `--results-dir`
(MMV scripts also take `--num-vectors` and `--submatrix-number`, ctypes scripts `--ctypes-dir`);
run one with `--help` for the defaults.

## Tests and CI

```bash
python -m pytest        # after `make cpu`, the C libraries are checked too
```

- Every single-vector variant (QR, Cholesky, matrix inversion lemma) must select the same atoms
  and return the same coefficients as naive OMP, including on dictionaries with non-unit-norm columns.
- Every incremental-QR MMV variant must match its least-squares version.
- Every C library (and every CUDA library, on a machine with a GPU) must match the Python reference.

GitHub Actions builds the C libraries and runs the whole suite on each push, and compiles every
CUDA source with `nvcc` in a CUDA container. CI has no GPU, so the CUDA libraries are tested only
on a GPU machine.

## Limitations

- Double precision and column-major input only.
- Cholesky and matrix-inversion-lemma variants exist only in Python.
- The MMV CUDA versions select atoms on the host (see result 2); the sliding-window variant is the
  fix in progress and has no benchmark results yet.
- Benchmarks use random Gaussian dictionaries and noiseless measurements.

## Author

Rayane Bazi, MSc in Computer Engineering, École polytechnique de Bruxelles (ULB).
