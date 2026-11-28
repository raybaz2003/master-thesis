"""
CPU-vs-CUDA ctypes timing benchmark for the MMV / OMMP family implementations.

Purpose
-------
Compare the same implementation in C and CUDA in terms of execution time only.
For every generated problem instance, the CPU and CUDA versions of the same
algorithm receive the exact same A and B matrices.

Expected shared libraries, produced by the Makefile:
    build/libOMMP.so
    build/libOMMP_QR.so
    build/libOMPMMV.so
    build/libOMPMMV_QR.so
    build/libOMMPMMV.so
    build/libOMMPMMV_QR.so

    build/libOMMP_cuda.so
    build/libOMMP_QR_cuda.so
    build/libOMPMMV_cuda.so
    build/libOMPMMV_QR_cuda.so
    build/libOMMPMMV_cuda.so
    build/libOMMPMMV_QR_cuda.so

Run examples
------------
    make
    python OMMP_family_cpu_vs_cuda_time_ctypes.py

For GTX 1080 Ti:
    make CUDA_ARCH="-gencode arch=compute_61,code=sm_61"
    python OMMP_family_cpu_vs_cuda_time_ctypes.py

Notes
-----
- A and B are generated in Python.
- A and B are converted to float64 Fortran/column-major order before ctypes calls.
- The returned C/CUDA structs are read only to free memory and verify that a result
  was produced; this benchmark plots timing only.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


class MMVResult(ct.Structure):
    """Compatible with the generated C and CUDA result structs.

    All generated files share the same first fields:
        double* x_s;
        int*    support;
        int     k;
        double  residual_value;   // residual_norm or residual_energy
    """

    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_value", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class LibrarySpec:
    name: str
    cpu_library: str
    cpu_function: str
    cuda_library: str
    cuda_function: str
    has_submatrix_number: bool = False


VARIANTS: List[LibrarySpec] = [
    LibrarySpec("OMMP", "libOMMP.so", "ommp_function", "libOMMP_cuda.so", "ommp_cuda_function"),
    LibrarySpec("OMMP_QR", "libOMMP_QR.so", "ommp_qr_function", "libOMMP_QR_cuda.so", "ommp_qr_cuda_function"),
    LibrarySpec("OMPMMV", "libOMPMMV.so", "ompmmv_function", "libOMPMMV_cuda.so", "ompmmv_cuda_function"),
    LibrarySpec("OMPMMV_QR", "libOMPMMV_QR.so", "ompmmv_qr_function", "libOMPMMV_QR_cuda.so", "ompmmv_qr_cuda_function"),
    LibrarySpec("OMMPMMV", "libOMMPMMV.so", "ommpmmv_function", "libOMMPMMV_cuda.so", "ommpmmv_cuda_function", True),
    LibrarySpec("OMMPMMV_QR", "libOMMPMMV_QR.so", "ommpmmv_qr_function", "libOMMPMMV_QR_cuda.so", "ommpmmv_qr_cuda_function", True),
]


class SharedVariant:
    """ctypes wrapper for one CPU or CUDA shared-library implementation."""

    def __init__(self, library: str, function: str, ctypes_dir: str, has_submatrix_number: bool, backend: str):
        self.backend = backend
        self.has_submatrix_number = has_submatrix_number
        self.path = os.path.abspath(os.path.join(ctypes_dir, library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                "Build first with `make`, or separately with `make cpu` and `make cuda`."
            )

        self.lib = ct.CDLL(self.path)
        self.func = getattr(self.lib, function)
        self.func.restype = ct.POINTER(MMVResult)

        # CPU generated functions:
        #   non-submatrix: f(A, B, m, n, num_vectors, epsilon, support_size)
        #   submatrix:     f(A, B, m, n, num_vectors, epsilon, support_size, submatrix_number)
        # CUDA generated functions:
        #   non-submatrix: f(A, B, m, n, num_vectors, epsilon, support_size)
        #   submatrix:     f(A, B, m, n, num_vectors, submatrix_number, epsilon, support_size)
        if backend == "cpu":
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
        elif backend == "cuda":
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
        else:
            raise ValueError("backend must be 'cpu' or 'cuda'")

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

        if self.backend == "cpu":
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
        else:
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


@dataclass
class VariantPair:
    name: str
    cpu: SharedVariant
    cuda: SharedVariant
    has_submatrix_number: bool


def _load_variant_pairs(ctypes_dir: str, selected_variants: Optional[Set[str]]) -> List[VariantPair]:
    pairs: List[VariantPair] = []
    for spec in VARIANTS:
        if selected_variants is not None and spec.name not in selected_variants:
            continue
        pairs.append(
            VariantPair(
                name=spec.name,
                cpu=SharedVariant(spec.cpu_library, spec.cpu_function, ctypes_dir, spec.has_submatrix_number, "cpu"),
                cuda=SharedVariant(spec.cuda_library, spec.cuda_function, ctypes_dir, spec.has_submatrix_number, "cuda"),
                has_submatrix_number=spec.has_submatrix_number,
            )
        )
    return pairs


def _make_problem(m: int, n: int, k: int, num_vectors: int) -> Tuple[np.ndarray, np.ndarray]:
    """Create one MMV sparse recovery instance, same logic as the Python benchmark."""
    A = np.random.randn(m, n)

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)
    for i in range(num_vectors):
        X_true[support, i] = np.random.randn(k)

    B = A @ X_true
    return A, B


def _as_colmajor(x: np.ndarray) -> np.ndarray:
    return np.asfortranarray(x, dtype=np.float64)


def _time_call(variant: SharedVariant, A_c: np.ndarray, B_c: np.ndarray, eps: float, k: int, submatrix_number: int) -> Tuple[float, int]:
    start = time.perf_counter()
    selected_k = variant.run_once(A_c, B_c, eps, k, submatrix_number)
    elapsed = time.perf_counter() - start
    return elapsed, selected_k


def compare_cpu_vs_cuda_time(
    m: int,
    n: int,
    max_sparsity: int = 50,
    num_vectors: int = 8,
    trials: int = 500,
    eps_0: float = 1e-6,
    submatrix_number: int = 1,
    ctypes_dir: str = "build",
    results_dir: str = "results",
    seed: Optional[int] = None,
    selected_variants: Optional[Set[str]] = None,
    warmup: int = 1,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    pairs = _load_variant_pairs(ctypes_dir, selected_variants)
    if not pairs:
        raise ValueError("No variants selected")

    sparsity_levels = list(range(1, max_sparsity, 2))

    cpu_medians: Dict[str, List[float]] = {pair.name: [] for pair in pairs}
    cuda_medians: Dict[str, List[float]] = {pair.name: [] for pair in pairs}
    speedups: Dict[str, List[float]] = {pair.name: [] for pair in pairs}

    # Optional warmup, especially useful for CUDA context initialization.
    if warmup > 0:
        print("Warmup...")
        for _ in range(warmup):
            A, B = _make_problem(m, n, 1, num_vectors)
            A_c = _as_colmajor(A)
            B_c = _as_colmajor(B)
            for pair in pairs:
                pair.cpu.run_once(A_c, B_c, eps_0, 1, submatrix_number)
                pair.cuda.run_once(A_c, B_c, eps_0, 1, submatrix_number)

    for k in sparsity_levels:
        print(f"k={k}/{sparsity_levels[-1]}")
        cpu_times: Dict[str, List[float]] = {pair.name: [] for pair in pairs}
        cuda_times: Dict[str, List[float]] = {pair.name: [] for pair in pairs}

        for _ in range(trials):
            A, B = _make_problem(m, n, k, num_vectors)
            A_c = _as_colmajor(A)
            B_c = _as_colmajor(B)

            for pair in pairs:
                cpu_elapsed, _ = _time_call(pair.cpu, A_c, B_c, eps_0, k, submatrix_number)
                cuda_elapsed, _ = _time_call(pair.cuda, A_c, B_c, eps_0, k, submatrix_number)

                cpu_times[pair.name].append(cpu_elapsed)
                cuda_times[pair.name].append(cuda_elapsed)

        for pair in pairs:
            cpu_med = float(np.median(cpu_times[pair.name]))
            cuda_med = float(np.median(cuda_times[pair.name]))
            cpu_medians[pair.name].append(cpu_med)
            cuda_medians[pair.name].append(cuda_med)
            speedups[pair.name].append(cpu_med / cuda_med if cuda_med > 0.0 else np.inf)

    size_dir = os.path.join(results_dir, "C_vs_Cuda", f"m{m}_n{n}")
    os.makedirs(size_dir, exist_ok=True)

    # 1) One combined plot: CPU and CUDA curves for every implementation.
    fig, ax = plt.subplots(figsize=(13, 8))
    for pair in pairs:
        ax.plot(sparsity_levels, cpu_medians[pair.name], marker="o", linestyle="-", label=f"{pair.name} C")
        ax.plot(sparsity_levels, cuda_medians[pair.name], marker="s", linestyle="--", label=f"{pair.name} CUDA")
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Median Time (seconds)")
    ax.set_title(f"MMV Family: C vs CUDA Median Time (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    fig.tight_layout()
    combined_path = os.path.join(size_dir, "MMV_cpu_vs_cuda_time_all_variants.png")
    fig.savefig(combined_path, dpi=300)
    plt.close(fig)

    # 2) One speedup plot: CPU median / CUDA median.
    fig, ax = plt.subplots(figsize=(12, 7))
    for pair in pairs:
        ax.plot(sparsity_levels, speedups[pair.name], marker="^", label=pair.name)
    ax.axhline(1.0, linestyle=":", linewidth=1.5)
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Speedup = C median time / CUDA median time")
    ax.set_title(f"MMV Family: CUDA Speedup over C (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    speedup_path = os.path.join(size_dir, "MMV_cpu_vs_cuda_speedup.png")
    fig.savefig(speedup_path, dpi=300)
    plt.close(fig)

    # 3) One detailed plot per implementation.
    detailed_paths: List[str] = []
    for pair in pairs:
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(sparsity_levels, cpu_medians[pair.name], marker="o", label=f"{pair.name} C")
        ax.plot(sparsity_levels, cuda_medians[pair.name], marker="s", label=f"{pair.name} CUDA")
        ax.set_xlabel("Sparsity Level (k)")
        ax.set_ylabel("Median Time (seconds)")
        ax.set_title(f"{pair.name}: C vs CUDA Median Time (m={m}, n={n})")
        ax.grid(True, alpha=0.3)
        ax.legend()
        fig.tight_layout()
        path = os.path.join(size_dir, f"{pair.name}_cpu_vs_cuda_time.png")
        fig.savefig(path, dpi=300)
        plt.close(fig)
        detailed_paths.append(path)

    # 4) CSV for thesis tables / later plotting.
    csv_path = os.path.join(size_dir, "MMV_cpu_vs_cuda_time_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "sparsity_k", "cpu_median_seconds", "cuda_median_seconds", "speedup_cpu_over_cuda"])
        for pair in pairs:
            for idx, k in enumerate(sparsity_levels):
                writer.writerow([
                    pair.name,
                    k,
                    cpu_medians[pair.name][idx],
                    cuda_medians[pair.name][idx],
                    speedups[pair.name][idx],
                ])

    print("Saved:")
    print(f"- {combined_path}")
    print(f"- {speedup_path}")
    for path in detailed_paths:
        print(f"- {path}")
    print(f"- {csv_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare C and CUDA MMV implementations through ctypes, timing only.")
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
        help="Optional subset of variants to benchmark, e.g. --variants OMPMMV OMPMMV_QR",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compare_cpu_vs_cuda_time(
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
