"""
CUDA ctypes benchmark for the MMV / OMMP family implementations.

This mirrors the Python benchmark OMMP_family_comparison.py:
- matrices A and B are generated in Python
- A and B are converted to float64 column-major / Fortran order before ctypes calls
- one CUDA shared library is loaded per implementation
- results are read from the returned C/CUDA struct fields: x_s, support, k, residual
- metrics are the same: median execution time, support recovery rate, and average selected-support ratio

Expected shared libraries, produced by the Makefile:
    build/libOMMP_cuda.so
    build/libOMMP_QR_cuda.so
    build/libOMPMMV_cuda.so
    build/libOMPMMV_QR_cuda.so
    build/libOMMPMMV_cuda.so
    build/libOMMPMMV_QR_cuda.so

Run example:
    make cuda
    python OMMP_family_comparison_cuda_ctypes.py

GTX 1080 Ti build example:
    make cuda CUDA_ARCH="-gencode arch=compute_61,code=sm_61"
"""

from __future__ import annotations

import argparse
import ctypes as ct
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


class MMVCUDAResult(ct.Structure):
    """Compatible with all generated CUDA MMV result structs.

    CUDA structs use either residual_norm or residual_energy as the fourth double.
    The benchmark only needs x_s, support and k, so the exact fourth-field name
    does not matter as long as the layout is the same.
    """

    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_value", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class CUDAVariantSpec:
    name: str
    library: str
    function: str
    has_submatrix_number: bool = False


CUDA_VARIANTS: List[CUDAVariantSpec] = [
    CUDAVariantSpec("OMMP_CUDA", "libOMMP_cuda.so", "ommp_cuda_function"),
    CUDAVariantSpec("OMMP_QR_CUDA", "libOMMP_QR_cuda.so", "ommp_qr_cuda_function"),
    CUDAVariantSpec("OMPMMV_CUDA", "libOMPMMV_cuda.so", "ompmmv_cuda_function"),
    CUDAVariantSpec("OMPMMV_QR_CUDA", "libOMPMMV_QR_cuda.so", "ompmmv_qr_cuda_function"),
    CUDAVariantSpec("OMMPMMV_CUDA", "libOMMPMMV_cuda.so", "ommpmmv_cuda_function", True),
    CUDAVariantSpec("OMMPMMV_QR_CUDA", "libOMMPMMV_QR_cuda.so", "ommpmmv_qr_cuda_function", True),
]


class CUDAVariant:
    def __init__(self, spec: CUDAVariantSpec, ctypes_dir: str):
        self.spec = spec
        self.path = os.path.abspath(os.path.join(ctypes_dir, spec.library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                "Build the CUDA libraries first, for example:\n"
                "    make cuda\n"
                "or for GTX 1080 Ti:\n"
                "    make cuda CUDA_ARCH=\"-gencode arch=compute_61,code=sm_61\""
            )

        self.lib = ct.CDLL(self.path)
        self.func = getattr(self.lib, spec.function)
        self.func.restype = ct.POINTER(MMVCUDAResult)

        # CUDA function signatures:
        #   regular MMV/OMMP:
        #       f(A, B, m, n, num_vectors, epsilon, max_iterations)
        #   OMMPMMV variants:
        #       f(A, B, m, n, num_vectors, submatrix_number, epsilon, max_iterations)
        if spec.has_submatrix_number:
            self.func.argtypes = [
                DOUBLE_PTR,
                DOUBLE_PTR,
                ct.c_int,
                ct.c_int,
                ct.c_int,
                ct.c_int,
                ct.c_double,
                ct.c_int,
            ]
        else:
            self.func.argtypes = [
                DOUBLE_PTR,
                DOUBLE_PTR,
                ct.c_int,
                ct.c_int,
                ct.c_int,
                ct.c_double,
                ct.c_int,
            ]

        self._libc = ct.CDLL(None)
        self._libc.free.argtypes = [ct.c_void_p]
        self._libc.free.restype = None

    def run(
        self,
        A_colmajor: np.ndarray,
        B_colmajor: np.ndarray,
        epsilon: float,
        support_size: int,
        submatrix_number: int,
    ) -> Tuple[np.ndarray, np.ndarray, int, float]:
        m, n = A_colmajor.shape
        b_m, num_vectors = B_colmajor.shape
        if b_m != m:
            raise ValueError(f"A and B dimensions do not match: A={A_colmajor.shape}, B={B_colmajor.shape}")

        A_ptr = A_colmajor.ctypes.data_as(DOUBLE_PTR)
        B_ptr = B_colmajor.ctypes.data_as(DOUBLE_PTR)

        if self.spec.has_submatrix_number:
            result_ptr = self.func(
                A_ptr,
                B_ptr,
                int(m),
                int(n),
                int(num_vectors),
                int(submatrix_number),
                float(epsilon),
                int(support_size),
            )
        else:
            result_ptr = self.func(
                A_ptr,
                B_ptr,
                int(m),
                int(n),
                int(num_vectors),
                float(epsilon),
                int(support_size),
            )

        if not bool(result_ptr):
            raise RuntimeError(f"{self.spec.name} returned NULL")

        result = result_ptr.contents
        selected_k = int(result.k)
        residual_value = float(result.residual_value)

        if selected_k > 0:
            support = np.ctypeslib.as_array(result.support, shape=(selected_k,)).copy().astype(np.int32, copy=False)
            x_s_flat = np.ctypeslib.as_array(result.x_s, shape=(selected_k * num_vectors,)).copy()
            x_s = x_s_flat.reshape((selected_k, num_vectors), order="F")
        else:
            support = np.empty(0, dtype=np.int32)
            x_s = np.empty((0, num_vectors), dtype=np.float64)

        # The CUDA implementations return host memory allocated with malloc.
        if bool(result.x_s):
            self._libc.free(ct.cast(result.x_s, ct.c_void_p))
        if bool(result.support):
            self._libc.free(ct.cast(result.support, ct.c_void_p))
        self._libc.free(ct.cast(result_ptr, ct.c_void_p))

        return x_s, support, selected_k, residual_value


def _make_problem(m: int, n: int, k: int, num_vectors: int) -> Tuple[np.ndarray, np.ndarray, Set[int]]:
    """Create one MMV sparse recovery instance with shared support, exactly like the Python benchmark."""
    A = np.random.randn(m, n)

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)
    for i in range(num_vectors):
        X_true[support, i] = np.random.randn(k)

    B = A @ X_true
    return A, B, set(int(i) for i in support)


def _as_cuda_colmajor(x: np.ndarray) -> np.ndarray:
    """Return float64 Fortran-order array for cuBLAS/LAPACK-style column-major storage."""
    return np.asfortranarray(x, dtype=np.float64)


def _load_cuda_variants(ctypes_dir: str) -> List[CUDAVariant]:
    return [CUDAVariant(spec, ctypes_dir) for spec in CUDA_VARIANTS]


def compare_ommp_family_cuda_ctypes(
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
) -> None:
    """Benchmark CUDA MMV support recovery/time through ctypes."""
    if seed is not None:
        np.random.seed(seed)

    variants = _load_cuda_variants(ctypes_dir)
    variant_order = [v.spec.name for v in variants]
    sparsity_levels = list(range(1, max_sparsity, 2))

    median_times: Dict[str, List[float]] = {name: [] for name in variant_order}
    recovery_rates: Dict[str, List[float]] = {name: [] for name in variant_order}
    avg_selected_support_ratio: Dict[str, List[float]] = {name: [] for name in variant_order}

    for k in sparsity_levels:
        print(f"k={k}/{sparsity_levels[-1]}")
        trial_times: Dict[str, List[float]] = {name: [] for name in variant_order}
        successful_recoveries: Dict[str, int] = {name: 0 for name in variant_order}
        total_selected_atoms: Dict[str, int] = {name: 0 for name in variant_order}

        for _ in range(trials):
            A, B, support_true = _make_problem(m, n, k, num_vectors)
            A_c = _as_cuda_colmajor(A)
            B_c = _as_cuda_colmajor(B)

            for variant in variants:
                name = variant.spec.name
                start = time.perf_counter()
                _, support_est_array, selected_atoms, _ = variant.run(
                    A_c,
                    B_c,
                    epsilon=eps_0,
                    support_size=k,
                    submatrix_number=submatrix_number,
                )
                elapsed = time.perf_counter() - start

                support_est = set(int(i) for i in support_est_array)
                trial_times[name].append(elapsed)
                total_selected_atoms[name] += int(selected_atoms)

                if support_true.issubset(support_est):
                    successful_recoveries[name] += 1

        for name in variant_order:
            median_times[name].append(float(np.median(trial_times[name])))
            recovery_rates[name].append(successful_recoveries[name] / trials)
            avg_selected_support_ratio[name].append(total_selected_atoms[name] / (trials * k))

    os.makedirs(results_dir, exist_ok=True)

    fig1, ax1 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax1.plot(sparsity_levels, median_times[name], marker="o", label=name)
    ax1.set_xlabel("Sparsity Level (k)")
    ax1.set_ylabel("Median Time (seconds)")
    ax1.set_title("OMMP Family Time Complexity (CUDA ctypes, Median)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    time_path = os.path.join(results_dir, "OMMP_family_time_complexity_cuda_ctypes.png")
    fig1.savefig(time_path, dpi=300)

    fig2, ax2 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax2.plot(sparsity_levels, recovery_rates[name], marker="s", label=name)
    ax2.set_xlabel("Sparsity Level (k)")
    ax2.set_ylabel("Support Recovery Rate")
    ax2.set_title("OMMP Family Support Recovery (CUDA ctypes)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    recovery_path = os.path.join(results_dir, "OMMP_family_support_recovery_cuda_ctypes.png")
    fig2.savefig(recovery_path, dpi=300)

    fig3, ax3 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax3.plot(sparsity_levels, avg_selected_support_ratio[name], marker="^", label=name)
    ax3.set_xlabel("Sparsity Level (k)")
    ax3.set_ylabel("Average Selected-Support Ratio")
    ax3.set_title("OMMP Family Average Selected-Support Ratio (CUDA ctypes)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    iterations_path = os.path.join(results_dir, "OMMP_family_average_iterations_cuda_ctypes.png")
    fig3.savefig(iterations_path, dpi=300)

    print("Saved:")
    print(f"- {time_path}")
    print(f"- {recovery_path}")
    print(f"- {iterations_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark CUDA MMV OMP family implementations through ctypes.")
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
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compare_ommp_family_cuda_ctypes(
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
    )
