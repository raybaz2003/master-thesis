"""
CPU-vs-CUDA ctypes timing benchmark for the SMV OMP_QR implementation.

Purpose
-------
Compare the same OMP_QR implementation in C and CUDA in terms of execution time only.
For every generated problem instance, the CPU and CUDA versions receive the exact same
A and b arrays.

Expected shared libraries, produced by the Makefile:
    build/libOMP_QR.so
    build/libOMP_QR_cuda.so

Run examples
------------
    make
    python3 -u benchmarks/SMV_OMP_QR_cpu_vs_cuda_time_ctypes.py \
        --ctypes-dir build \
        --m 256 \
        --n 1024 \
        --max-sparsity 128 \
        --trials 100

Example with nohup:
    nohup python3 -u benchmarks/SMV_OMP_QR_cpu_vs_cuda_time_ctypes.py \
        --ctypes-dir build \
        --m 2048 \
        --n 8192 \
        --max-sparsity 128 \
        --trials 100 \
        --seed 42 \
        > smv_big.log 2>&1 &

Notes
-----
- A and b are generated in Python.
- A and b are converted to float64 Fortran/column-major order before ctypes calls.
- The returned structs are read only to free memory and verify that a result was produced.
- This benchmark plots timing only.
- The CUDA timing includes the current implementation overhead, including memory allocation
  and host-device transfers inside the CUDA function.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import csv
import os
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


class OMPResult(ct.Structure):
    """Compatible with OMP_QR.c and OMP_QR_cuda.cu result structs.

    Both files define:
        double* x_s;
        int*    support;
        int     k;
        double  residual_energy;
    """

    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_energy", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class LibrarySpec:
    name: str = "OMP_QR"
    cpu_library: str = "libOMP_QR.so"
    cpu_function: str = "omp_qr_function"
    cuda_library: str = "libOMP_QR_cuda.so"
    cuda_function: str = "omp_qr_function"


class SharedOMPQR:
    """ctypes wrapper for one CPU or CUDA OMP_QR shared-library implementation."""

    def __init__(self, library: str, function: str, ctypes_dir: str, backend: str):
        self.backend = backend
        self.path = os.path.abspath(os.path.join(ctypes_dir, library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                "Build first with `make`, or check --ctypes-dir.\n"
                "Expected names from your Makefile: libOMP_QR.so and libOMP_QR_cuda.so."
            )

        self.lib = ct.CDLL(self.path)
        self.func = getattr(self.lib, function)
        self.func.restype = ct.POINTER(OMPResult)

        # OMP_Result* omp_qr_function(double* A, double* b, int m, int n,
        #                             double epsilon, int max_iterations)
        self.func.argtypes = [
            DOUBLE_PTR,
            DOUBLE_PTR,
            ct.c_int,
            ct.c_int,
            ct.c_double,
            ct.c_int,
        ]

        self._libc = ct.CDLL(None)
        self._libc.free.argtypes = [ct.c_void_p]
        self._libc.free.restype = None

    def run_once(
        self,
        A_colmajor: np.ndarray,
        b_colmajor: np.ndarray,
        epsilon: float,
        support_size: int,
    ) -> int:
        """Run once and return selected support size k. Timing is done outside."""
        m, n = A_colmajor.shape

        if b_colmajor.ndim == 2:
            if b_colmajor.shape != (m, 1):
                raise ValueError(f"b must have shape ({m},) or ({m}, 1), got {b_colmajor.shape}")
            b_flat = b_colmajor.reshape(-1)
        elif b_colmajor.ndim == 1:
            if b_colmajor.shape[0] != m:
                raise ValueError(f"b must have length {m}, got {b_colmajor.shape[0]}")
            b_flat = b_colmajor
        else:
            raise ValueError(f"b must be 1D or 2D, got ndim={b_colmajor.ndim}")

        A_ptr = A_colmajor.ctypes.data_as(DOUBLE_PTR)
        b_ptr = b_flat.ctypes.data_as(DOUBLE_PTR)

        result_ptr = self.func(
            A_ptr,
            b_ptr,
            int(m),
            int(n),
            float(epsilon),
            int(support_size),
        )

        if not bool(result_ptr):
            raise RuntimeError(f"{self.path} returned NULL")

        result = result_ptr.contents
        selected_k = int(result.k)

        # Free host memory allocated by the implementation after timing has stopped.
        if bool(result.x_s):
            self._libc.free(ct.cast(result.x_s, ct.c_void_p))
        if bool(result.support):
            self._libc.free(ct.cast(result.support, ct.c_void_p))
        self._libc.free(ct.cast(result_ptr, ct.c_void_p))

        return selected_k


def _make_problem(m: int, n: int, k: int, normalize_columns: bool = False) -> Tuple[np.ndarray, np.ndarray]:
    """Create one noiseless SMV sparse recovery instance."""
    A = np.random.randn(m, n)

    if normalize_columns:
        norms = np.linalg.norm(A, axis=0)
        norms[norms == 0.0] = 1.0
        A = A / norms

    x_true = np.zeros(n)
    support = np.random.choice(n, k, replace=False)
    x_true[support] = np.random.randn(k)

    b = A @ x_true
    return A, b


def _as_colmajor(x: np.ndarray) -> np.ndarray:
    return np.asfortranarray(x, dtype=np.float64)


def _time_call(
    variant: SharedOMPQR,
    A_c: np.ndarray,
    b_c: np.ndarray,
    eps: float,
    k: int,
) -> Tuple[float, int]:
    start = time.perf_counter()
    selected_k = variant.run_once(A_c, b_c, eps, k)
    elapsed = time.perf_counter() - start
    return elapsed, selected_k


def compare_cpu_vs_cuda_time(
    m: int,
    n: int,
    max_sparsity: int = 128,
    trials: int = 100,
    eps_0: float = 1e-6,
    ctypes_dir: str = "build",
    results_dir: str = "results",
    seed: Optional[int] = None,
    warmup: int = 1,
    normalize_columns: bool = False,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    spec = LibrarySpec()
    cpu = SharedOMPQR(spec.cpu_library, spec.cpu_function, ctypes_dir, "cpu")
    cuda = SharedOMPQR(spec.cuda_library, spec.cuda_function, ctypes_dir, "cuda")

    sparsity_levels = list(range(1, max_sparsity, 2))

    cpu_medians: List[float] = []
    cuda_medians: List[float] = []
    speedups: List[float] = []

    # Optional warmup, especially useful for CUDA context initialization.
    if warmup > 0:
        print("Warmup...", flush=True)
        for _ in range(warmup):
            A, b = _make_problem(m, n, 1, normalize_columns=normalize_columns)
            A_c = _as_colmajor(A)
            b_c = _as_colmajor(b)
            cpu.run_once(A_c, b_c, eps_0, 1)
            cuda.run_once(A_c, b_c, eps_0, 1)

    for k in sparsity_levels:
        print(f"k={k}/{sparsity_levels[-1]}", flush=True)

        cpu_times: List[float] = []
        cuda_times: List[float] = []

        for _ in range(trials):
            A, b = _make_problem(m, n, k, normalize_columns=normalize_columns)
            A_c = _as_colmajor(A)
            b_c = _as_colmajor(b)

            cpu_elapsed, _ = _time_call(cpu, A_c, b_c, eps_0, k)
            cuda_elapsed, _ = _time_call(cuda, A_c, b_c, eps_0, k)

            cpu_times.append(cpu_elapsed)
            cuda_times.append(cuda_elapsed)

        cpu_med = float(np.median(cpu_times))
        cuda_med = float(np.median(cuda_times))
        cpu_medians.append(cpu_med)
        cuda_medians.append(cuda_med)
        speedups.append(cpu_med / cuda_med if cuda_med > 0.0 else np.inf)

    size_dir = os.path.join(results_dir, "C_vs_Cuda", "SMV", f"m{m}_n{n}")
    os.makedirs(size_dir, exist_ok=True)

    # 1) Combined plot: CPU and CUDA curves.
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(sparsity_levels, cpu_medians, marker="o", linestyle="-", label="OMP_QR C")
    ax.plot(sparsity_levels, cuda_medians, marker="s", linestyle="--", label="OMP_QR CUDA")
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Median Time (seconds)")
    ax.set_title(f"SMV OMP_QR: C vs CUDA Median Time (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    combined_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_time.png")
    fig.savefig(combined_path, dpi=300)
    plt.close(fig)

    # 2) Speedup plot: CPU median / CUDA median.
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(sparsity_levels, speedups, marker="^", label="OMP_QR")
    ax.axhline(1.0, linestyle=":", linewidth=1.5)
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Speedup = C median time / CUDA median time")
    ax.set_title(f"SMV OMP_QR: CUDA Speedup over C (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    speedup_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_speedup.png")
    fig.savefig(speedup_path, dpi=300)
    plt.close(fig)

    # 3) CSV for thesis tables / later plotting.
    csv_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_time_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["sparsity_k", "cpu_median_seconds", "cuda_median_seconds", "speedup_cpu_over_cuda"])
        for idx, k in enumerate(sparsity_levels):
            writer.writerow([
                k,
                cpu_medians[idx],
                cuda_medians[idx],
                speedups[idx],
            ])

    print("Saved:", flush=True)
    print(f"- {combined_path}", flush=True)
    print(f"- {speedup_path}", flush=True)
    print(f"- {csv_path}", flush=True)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare C and CUDA SMV OMP_QR implementations through ctypes, timing only.")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=128)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--ctypes-dir", default="build")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--normalize-columns",
        action="store_true",
        help="Normalize generated dictionary columns before generating b.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compare_cpu_vs_cuda_time(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        trials=args.trials,
        eps_0=args.eps,
        ctypes_dir=args.ctypes_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        warmup=args.warmup,
        normalize_columns=args.normalize_columns,
    )
