"""
CUDA timing benchmark for OMMP_QR, OMMPMMV_QR, and sliding-window hybrid implementations.

Purpose
-------
Compare three CUDA shared-library implementations in terms of execution time only:

    build/libOMMP_QR_cuda.so
    build/libOMMPMMV_QR_cuda.so
    build/libsliding_windows_hybrid.so

Expected CUDA source names:
    Cuda_implementation/OMMP_QR_cuda.cu
    Cuda_implementation/OMMPMMV_QR_cuda.cu
    Cuda_implementation/sliding_windows_hybrid.cu

Run examples
------------
    make cuda
    python OMMP_QR_OMMPMMV_QR_sliding_cuda_time_ctypes.py

For GTX 1080 Ti:
    make cuda CUDA_ARCH="-gencode arch=compute_61,code=sm_61"
    python OMMP_QR_OMMPMMV_QR_sliding_cuda_time_ctypes.py

Notes
-----
- A and B are generated in Python.
- A and B are converted to float64 Fortran/column-major order before ctypes calls.
- The returned structs are read only to free memory and verify that a result
  was produced; this benchmark plots timing only.
- sliding_windows_hybrid is treated as a submatrix/window-size implementation:
      f(A, B, m, n, num_vectors, submatrix_number, epsilon, support_size)
  If your exported C function name is different, edit SLIDING_FUNCTION_CANDIDATES below.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


class MMVResult(ct.Structure):
    """Compatible with the C/CUDA result structs used by the OMMP family.

    Expected first fields:
        double* x_s;
        int*    support;
        int     k;
        double  residual_value;
    """

    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_value", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


# sliding_windows_hybrid.cu exports the same entry point as OMMPMMV_QR_cuda.cu;
# the other names are kept as fallbacks for older builds.
SLIDING_FUNCTION_CANDIDATES = [
    "ommpmmv_qr_cuda_function",
    "sliding_windows_hybrid_function",
    "sliding_window_hybrid_function",
    "sliding_windows_function",
    "sliding_omp_mmv_function",
    "sliding_omp_mmv",
]


@dataclass(frozen=True)
class CudaLibrarySpec:
    name: str
    cuda_library: str
    cuda_functions: Sequence[str]
    has_submatrix_number: bool = False


VARIANTS: List[CudaLibrarySpec] = [
    CudaLibrarySpec(
        name="OMMP_QR_cuda",
        cuda_library="libOMMP_QR_cuda.so",
        cuda_functions=("ommp_qr_cuda_function",),
        has_submatrix_number=False,
    ),
    CudaLibrarySpec(
        name="OMMPMMV_QR_cuda",
        cuda_library="libOMMPMMV_QR_cuda.so",
        cuda_functions=("ommpmmv_qr_cuda_function",),
        has_submatrix_number=True,
    ),
    CudaLibrarySpec(
        name="sliding_windows_hybrid",
        cuda_library="libsliding_windows_hybrid.so",
        cuda_functions=tuple(SLIDING_FUNCTION_CANDIDATES),
        has_submatrix_number=True,
    ),
]


class SharedCudaVariant:
    """ctypes wrapper for one CUDA shared-library implementation."""

    def __init__(
        self,
        library: str,
        functions: Sequence[str],
        ctypes_dir: str,
        has_submatrix_number: bool,
    ):
        self.has_submatrix_number = has_submatrix_number
        self.path = os.path.abspath(os.path.join(ctypes_dir, library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                "Build first with `make cuda` or with the appropriate Makefile target."
            )

        self.lib = ct.CDLL(self.path)

        self.func = None
        tried = []
        for function in functions:
            tried.append(function)
            try:
                self.func = getattr(self.lib, function)
                self.function_name = function
                break
            except AttributeError:
                continue

        if self.func is None:
            raise AttributeError(
                f"None of the expected functions were found in {self.path}.\n"
                f"Tried: {', '.join(tried)}\n"
                "Check the exported function name in your .cu file and update this benchmark."
            )

        self.func.restype = ct.POINTER(MMVResult)

        # CUDA generated functions in this project:
        #   non-submatrix: f(A, B, m, n, num_vectors, epsilon, support_size)
        #   submatrix:     f(A, B, m, n, num_vectors, submatrix_number, epsilon, support_size)
        if has_submatrix_number:
            self.func.argtypes = [
                DOUBLE_PTR, DOUBLE_PTR,
                ct.c_int, ct.c_int, ct.c_int,
                ct.c_int, ct.c_double, ct.c_int,
            ]
        else:
            self.func.argtypes = [
                DOUBLE_PTR, DOUBLE_PTR,
                ct.c_int, ct.c_int, ct.c_int,
                ct.c_double, ct.c_int,
            ]

        self._libc = ct.CDLL(None)
        self._libc.free.argtypes = [ct.c_void_p]
        self._libc.free.restype = None

    def run_once(
        self,
        A_colmajor: np.ndarray,
        B_colmajor: np.ndarray,
        epsilon: float,
        support_size: int,
        submatrix_number: int,
    ) -> int:
        """Run once and return selected support size k. Timing is done outside."""
        m, n = A_colmajor.shape
        bm, num_vectors = B_colmajor.shape
        if bm != m:
            raise ValueError(f"A and B dimensions are incompatible: A={A_colmajor.shape}, B={B_colmajor.shape}")

        A_ptr = A_colmajor.ctypes.data_as(DOUBLE_PTR)
        B_ptr = B_colmajor.ctypes.data_as(DOUBLE_PTR)

        if self.has_submatrix_number:
            result_ptr = self.func(
                A_ptr, B_ptr,
                int(m), int(n), int(num_vectors),
                int(submatrix_number), float(epsilon), int(support_size),
            )
        else:
            result_ptr = self.func(
                A_ptr, B_ptr,
                int(m), int(n), int(num_vectors),
                float(epsilon), int(support_size),
            )

        if not bool(result_ptr):
            raise RuntimeError(f"{self.path}::{self.function_name} returned NULL")

        result = result_ptr.contents
        selected_k = int(result.k)

        # Free host memory allocated by the implementation after timing has stopped.
        if bool(result.x_s):
            self._libc.free(ct.cast(result.x_s, ct.c_void_p))
        if bool(result.support):
            self._libc.free(ct.cast(result.support, ct.c_void_p))
        self._libc.free(ct.cast(result_ptr, ct.c_void_p))

        return selected_k


@dataclass
class BenchmarkVariant:
    name: str
    cuda: SharedCudaVariant
    has_submatrix_number: bool


def _load_variants(ctypes_dir: str, selected_variants: Optional[Set[str]]) -> List[BenchmarkVariant]:
    variants: List[BenchmarkVariant] = []
    for spec in VARIANTS:
        if selected_variants is not None and spec.name not in selected_variants:
            continue
        variants.append(
            BenchmarkVariant(
                name=spec.name,
                cuda=SharedCudaVariant(
                    spec.cuda_library,
                    spec.cuda_functions,
                    ctypes_dir,
                    spec.has_submatrix_number,
                ),
                has_submatrix_number=spec.has_submatrix_number,
            )
        )
    return variants


def _make_problem(m: int, n: int, k: int, num_vectors: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create one MMV sparse recovery instance, same logic as the original benchmark."""
    A = np.random.randn(m, n)

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)
    for i in range(num_vectors):
        X_true[support, i] = np.random.randn(k)

    B = A @ X_true
    return A, B


def _as_colmajor(x: np.ndarray) -> np.ndarray:
    return np.asfortranarray(x, dtype=np.float64)


def _time_call(
    variant: SharedCudaVariant,
    A_c: np.ndarray,
    B_c: np.ndarray,
    eps: float,
    k: int,
    submatrix_number: int,
) -> Tuple[float, int]:
    start = time.perf_counter()
    selected_k = variant.run_once(A_c, B_c, eps, k, submatrix_number)
    elapsed = time.perf_counter() - start
    return elapsed, selected_k


def compare_cuda_time(
    m: int,
    n: int,
    max_sparsity: int = 50,
    num_vectors: int = 16,
    trials: int = 500,
    eps_0: float = 1e-6,
    submatrix_number: int = 4,
    ctypes_dir: str = "build",
    results_dir: str = "results",
    seed: Optional[int] = None,
    selected_variants: Optional[Set[str]] = None,
    warmup: int = 1,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    variants = _load_variants(ctypes_dir, selected_variants)
    if not variants:
        raise ValueError("No variants selected")

    if submatrix_number < 1:
        raise ValueError("--submatrix-number must be >= 1")
    if submatrix_number > num_vectors:
        raise ValueError("--submatrix-number/window-size cannot be larger than --num-vectors")

    sparsity_levels = list(range(1, max_sparsity, 2))

    cuda_medians: Dict[str, List[float]] = {variant.name: [] for variant in variants}

    # Optional warmup, especially useful for CUDA context initialization.
    if warmup > 0:
        print("Warmup...")
        for _ in range(warmup):
            A, B = _make_problem(m, n, 1, num_vectors)
            A_c = _as_colmajor(A)
            B_c = _as_colmajor(B)
            for variant in variants:
                variant.cuda.run_once(A_c, B_c, eps_0, 1, submatrix_number)

    for k in sparsity_levels:
        print(f"k={k}/{sparsity_levels[-1]}")
        cuda_times: Dict[str, List[float]] = {variant.name: [] for variant in variants}

        for _ in range(trials):
            A, B = _make_problem(m, n, k, num_vectors)
            A_c = _as_colmajor(A)
            B_c = _as_colmajor(B)

            for variant in variants:
                cuda_elapsed, _ = _time_call(variant.cuda, A_c, B_c, eps_0, k, submatrix_number)
                cuda_times[variant.name].append(cuda_elapsed)

        for variant in variants:
            cuda_med = float(np.median(cuda_times[variant.name]))
            cuda_medians[variant.name].append(cuda_med)

    size_dir = os.path.join(
        results_dir,
        "Cuda_selected_variants",
        f"m{m}_n{n}_L{num_vectors}_window{submatrix_number}",
    )
    os.makedirs(size_dir, exist_ok=True)

    # 1) Combined timing plot.
    fig, ax = plt.subplots(figsize=(12, 7))
    for variant in variants:
        ax.plot(sparsity_levels, cuda_medians[variant.name], marker="o", label=variant.name)
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Median Time (seconds)")
    ax.set_title(
        f"CUDA Timing: OMMP_QR vs OMMPMMV_QR vs Sliding Windows "
        f"(m={m}, n={n}, L={num_vectors}, window={submatrix_number})"
    )
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    combined_path = os.path.join(size_dir, "cuda_time_selected_variants.png")
    fig.savefig(combined_path, dpi=300)
    plt.close(fig)

    # 2) Relative timing plot versus OMMP_QR_cuda baseline when available.
    baseline_name = "OMMP_QR_cuda"
    relative_paths: List[str] = []
    if baseline_name in cuda_medians:
        fig, ax = plt.subplots(figsize=(12, 7))
        baseline = np.array(cuda_medians[baseline_name], dtype=np.float64)
        for variant in variants:
            current = np.array(cuda_medians[variant.name], dtype=np.float64)
            ratio = baseline / current
            ax.plot(sparsity_levels, ratio, marker="^", label=f"{baseline_name} / {variant.name}")
        ax.axhline(1.0, linestyle=":", linewidth=1.5)
        ax.set_xlabel("Sparsity Level (k)")
        ax.set_ylabel("Relative speed = OMMP_QR_cuda median / variant median")
        ax.set_title(f"CUDA Relative Speed Against OMMP_QR_cuda (m={m}, n={n})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        relative_path = os.path.join(size_dir, "cuda_relative_speed_vs_OMMP_QR_cuda.png")
        fig.savefig(relative_path, dpi=300)
        plt.close(fig)
        relative_paths.append(relative_path)

    # 3) One detailed plot per implementation.
    detailed_paths: List[str] = []
    for variant in variants:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(sparsity_levels, cuda_medians[variant.name], marker="o", label=variant.name)
        ax.set_xlabel("Sparsity Level (k)")
        ax.set_ylabel("Median Time (seconds)")
        ax.set_title(f"{variant.name}: CUDA Median Time (m={m}, n={n}, L={num_vectors})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = os.path.join(size_dir, f"{variant.name}_cuda_time.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        detailed_paths.append(path)

    # 4) CSV for thesis tables / later plotting.
    csv_path = os.path.join(size_dir, "cuda_time_selected_variants_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "variant",
            "sparsity_k",
            "cuda_median_seconds",
            "m",
            "n",
            "num_vectors",
            "submatrix_number_or_window_size",
        ])
        for variant in variants:
            for idx, k in enumerate(sparsity_levels):
                writer.writerow([
                    variant.name,
                    k,
                    cuda_medians[variant.name][idx],
                    m,
                    n,
                    num_vectors,
                    submatrix_number,
                ])

    print("Loaded functions:")
    for variant in variants:
        print(f"- {variant.name}: {variant.cuda.path}::{variant.cuda.function_name}")

    print("Saved:")
    print(f"- {combined_path}")
    for path in relative_paths:
        print(f"- {path}")
    for path in detailed_paths:
        print(f"- {path}")
    print(f"- {csv_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare OMMP_QR_cuda, OMMPMMV_QR_cuda, and sliding_windows_hybrid through ctypes, timing only."
    )
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=128)
    parser.add_argument("--num-vectors", type=int, default=16)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--submatrix-number", type=int, default=4)
    parser.add_argument("--ctypes-dir", default="build")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument(
        "--variants",
        nargs="*",
        default=None,
        choices=[spec.name for spec in VARIANTS],
        help="Optional subset, e.g. --variants OMMP_QR_cuda sliding_windows_hybrid",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compare_cuda_time(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        num_vectors=args.num_vectors,
        trials=args.trials,
        eps_0=args.eps,
        submatrix_number=args.submatrix_number,
        ctypes_dir=args.ctypes_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        selected_variants=set(args.variants) if args.variants else None,
        warmup=args.warmup,
    )
