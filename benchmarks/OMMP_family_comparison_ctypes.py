"""
ctypes benchmark for the C / CUDA MMV OMP family implementations.

This mirrors the Python benchmark OMMP_family_comparison.py:
- same random MMV problem generation
- same variants
- same sparsity loop
- same metrics:
    1) median execution time
    2) support recovery rate
    3) average iterations ratio

Expected shared libraries, produced by the adapted Makefile:
    build/libOMMP.so
    build/libOMMP_QR.so
    build/libOMPMMV.so
    build/libOMPMMV_QR.so
    build/libOMMPMMV.so
    build/libOMMPMMV_QR.so

Optional CUDA shared libraries:
    build/libOMMP_cuda.so
    build/libOMMP_QR_cuda.so
    build/libOMPMMV_cuda.so
    build/libOMPMMV_QR_cuda.so
    build/libOMMPMMV_cuda.so
    build/libOMMPMMV_QR_cuda.so

Run examples:
    python OMMP_family_comparison_ctypes.py
    python OMMP_family_comparison_ctypes.py --backend cpu
    python OMMP_family_comparison_ctypes.py --backend cuda
    python OMMP_family_comparison_ctypes.py --backend both

Important:
- NumPy matrices are generated in Python and converted to Fortran/column-major
  float64 arrays before passing pointers to C/CUDA.
- Results are read from the returned C struct fields: x_s, support, k, residual.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import os
import time
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# ctypes result structs
# -----------------------------------------------------------------------------
# All generated MMV C/CUDA files have the same first fields:
#   double* x_s;
#   int*    support;
#   int     k;
# followed by either:
#   double residual_norm;
# or:
#   double residual_energy;
# The field name does not matter for this benchmark, so we use one compatible
# struct layout for all variants.

class MMVResult(ct.Structure):
    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_value", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class VariantSpec:
    name: str
    library: str
    function: str
    has_submatrix_number: bool = False


CPU_VARIANTS: List[VariantSpec] = [
    VariantSpec("OMMP", "libOMMP.so", "ommp_function"),
    VariantSpec("OMMP_QR", "libOMMP_QR.so", "ommp_qr_function"),
    VariantSpec("OMPMMV", "libOMPMMV.so", "ompmmv_function"),
    VariantSpec("OMPMMV_QR", "libOMPMMV_QR.so", "ompmmv_qr_function"),
    VariantSpec("OMMPMMV", "libOMMPMMV.so", "ommpmmv_function", has_submatrix_number=True),
    VariantSpec("OMMPMMV_QR", "libOMMPMMV_QR.so", "ommpmmv_qr_function", has_submatrix_number=True),
]

CUDA_VARIANTS: List[VariantSpec] = [
    VariantSpec("OMMP_CUDA", "libOMMP_cuda.so", "ommp_cuda_function"),
    VariantSpec("OMMP_QR_CUDA", "libOMMP_QR_cuda.so", "ommp_qr_cuda_function"),
    VariantSpec("OMPMMV_CUDA", "libOMPMMV_cuda.so", "ompmmv_cuda_function"),
    VariantSpec("OMPMMV_QR_CUDA", "libOMPMMV_QR_cuda.so", "ompmmv_qr_cuda_function"),
    VariantSpec("OMMPMMV_CUDA", "libOMMPMMV_cuda.so", "ommpmmv_cuda_function", has_submatrix_number=True),
    VariantSpec("OMMPMMV_QR_CUDA", "libOMMPMMV_QR_cuda.so", "ommpmmv_qr_cuda_function", has_submatrix_number=True),
]


class CVariant:
    """Small wrapper around one C/CUDA shared library function."""

    def __init__(self, spec: VariantSpec, ctypes_dir: str):
        self.spec = spec
        self.path = os.path.abspath(os.path.join(ctypes_dir, spec.library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                f"Build it first with make, for example: make cpu / make cuda / make all"
            )

        self.lib = ct.CDLL(self.path)
        self.func = getattr(self.lib, spec.function)
        self.func.restype = ct.POINTER(MMVResult)

        if spec.has_submatrix_number:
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

        # The implementations allocate the result struct and its arrays using malloc.
        # We can free them from Python after copying support/x_s.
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
            raise ValueError("A and B have incompatible dimensions")

        A_ptr = A_colmajor.ctypes.data_as(DOUBLE_PTR)
        B_ptr = B_colmajor.ctypes.data_as(DOUBLE_PTR)

        if self.spec.has_submatrix_number:
            result_ptr = self.func(
                A_ptr, B_ptr,
                m, n, num_vectors,
                int(submatrix_number), float(epsilon), int(support_size),
            )
        else:
            result_ptr = self.func(
                A_ptr, B_ptr,
                m, n, num_vectors,
                float(epsilon), int(support_size),
            )

        if not bool(result_ptr):
            raise RuntimeError(f"{self.spec.name} returned NULL")

        result = result_ptr.contents
        k = int(result.k)
        residual_value = float(result.residual_value)

        if k > 0:
            support = np.ctypeslib.as_array(result.support, shape=(k,)).copy()
            x_s = np.ctypeslib.as_array(result.x_s, shape=(k * num_vectors,)).copy()
            x_s = x_s.reshape((k, num_vectors), order="F")
        else:
            support = np.empty(0, dtype=np.int32)
            x_s = np.empty((0, num_vectors), dtype=np.float64)

        # Free C/CUDA malloc'ed host memory after copying.
        if bool(result.x_s):
            self._libc.free(ct.cast(result.x_s, ct.c_void_p))
        if bool(result.support):
            self._libc.free(ct.cast(result.support, ct.c_void_p))
        self._libc.free(ct.cast(result_ptr, ct.c_void_p))

        return x_s, support.astype(np.int32, copy=False), k, residual_value


# -----------------------------------------------------------------------------
# Problem generation: same as Python benchmark
# -----------------------------------------------------------------------------

def _make_problem(m: int, n: int, k: int, num_vectors: int) -> Tuple[np.ndarray, np.ndarray, Set[int]]:
    """Create one MMV sparse recovery instance with shared support."""
    A = np.random.randn(m, n)

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)
    for i in range(num_vectors):
        X_true[support, i] = np.random.randn(k)

    B = A @ X_true
    return A, B, set(int(i) for i in support)


def _as_c_colmajor(x: np.ndarray) -> np.ndarray:
    """Return float64 Fortran-order array, which matches CBLAS/LAPACK col-major."""
    return np.asfortranarray(x, dtype=np.float64)


def _load_variants(backend: str, ctypes_dir: str) -> List[CVariant]:
    specs: List[VariantSpec]
    if backend == "cpu":
        specs = CPU_VARIANTS
    elif backend == "cuda":
        specs = CUDA_VARIANTS
    elif backend == "both":
        specs = CPU_VARIANTS + CUDA_VARIANTS
    else:
        raise ValueError("backend must be one of: cpu, cuda, both")

    variants: List[CVariant] = []
    for spec in specs:
        variants.append(CVariant(spec, ctypes_dir))
    return variants


# -----------------------------------------------------------------------------
# Benchmark: mirrors OMMP_family_comparison.py
# -----------------------------------------------------------------------------

def compare_ommp_family_ctypes(
    m: int,
    n: int,
    max_sparsity: int = 50,
    num_vectors: int = 8,
    trials: int = 500,
    eps_0: float = 1e-6,
    submatrix_number: int = 1,
    backend: str = "cpu",
    ctypes_dir: str = "build",
    results_dir: str = "results",
    seed: Optional[int] = None,
) -> None:
    """Benchmark MMV support recovery/time for C/CUDA implementations through ctypes."""
    if seed is not None:
        np.random.seed(seed)

    variants = _load_variants(backend, ctypes_dir)
    variant_order = [v.spec.name for v in variants]
    sparsity_levels = list(range(1, max_sparsity, 2))

    median_times: Dict[str, List[float]] = {name: [] for name in variant_order}
    recovery_rates: Dict[str, List[float]] = {name: [] for name in variant_order}
    avg_iterations_ratio: Dict[str, List[float]] = {name: [] for name in variant_order}

    for k in sparsity_levels:
        print(f"k={k}/{max_sparsity - 1 if max_sparsity % 2 == 0 else max_sparsity - 2}")
        trial_times: Dict[str, List[float]] = {name: [] for name in variant_order}
        successful_recoveries: Dict[str, int] = {name: 0 for name in variant_order}
        total_selected_atoms: Dict[str, int] = {name: 0 for name in variant_order}

        for _ in range(trials):
            A, B, support_true = _make_problem(m, n, k, num_vectors)
            A_c = _as_c_colmajor(A)
            B_c = _as_c_colmajor(B)

            for variant in variants:
                name = variant.spec.name
                start = time.perf_counter()
                _, support_est_array, selected_atoms, _ = variant.run(
                    A_c, B_c,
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
            # The Python benchmark calls this "Average Iterations Ratio" but for
            # the returned C structs we directly observe k = number of selected atoms.
            # For OMMP-style batch algorithms this is the support-size ratio, which is
            # the closest value available from the struct without adding a separate
            # iteration counter field.
            avg_iterations_ratio[name].append(total_selected_atoms[name] / (trials * k))

    os.makedirs(results_dir, exist_ok=True)
    suffix = f"{backend}_ctypes"

    fig1, ax1 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax1.plot(sparsity_levels, median_times[name], marker="o", label=name)
    ax1.set_xlabel("Sparsity Level (k)")
    ax1.set_ylabel("Median Time (seconds)")
    ax1.set_title(f"OMMP Family Time Complexity ({backend.upper()} ctypes, Median)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    time_path = os.path.join(results_dir, f"OMMP_family_time_complexity_{suffix}.png")
    fig1.savefig(time_path, dpi=300)

    fig2, ax2 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax2.plot(sparsity_levels, recovery_rates[name], marker="s", label=name)
    ax2.set_xlabel("Sparsity Level (k)")
    ax2.set_ylabel("Support Recovery Rate")
    ax2.set_title(f"OMMP Family Support Recovery ({backend.upper()} ctypes)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    recovery_path = os.path.join(results_dir, f"OMMP_family_support_recovery_{suffix}.png")
    fig2.savefig(recovery_path, dpi=300)

    fig3, ax3 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax3.plot(sparsity_levels, avg_iterations_ratio[name], marker="^", label=name)
    ax3.set_xlabel("Sparsity Level (k)")
    ax3.set_ylabel("Average Selected-Support Ratio")
    ax3.set_title(f"OMMP Family Average Selected-Support Ratio ({backend.upper()} ctypes)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    iterations_path = os.path.join(results_dir, f"OMMP_family_average_iterations_{suffix}.png")
    fig3.savefig(iterations_path, dpi=300)

    print("Saved:")
    print(f"- {time_path}")
    print(f"- {recovery_path}")
    print(f"- {iterations_path}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark C/CUDA MMV OMP family implementations through ctypes.")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=128)
    parser.add_argument("--num-vectors", type=int, default=16)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--submatrix-number", type=int, default=4)
    parser.add_argument("--backend", choices=["cpu", "cuda", "both"], default="cpu")
    parser.add_argument("--ctypes-dir", default="build")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=None)
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    compare_ommp_family_ctypes(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        num_vectors=args.num_vectors,
        trials=args.trials,
        eps_0=args.eps,
        submatrix_number=args.submatrix_number,
        backend=args.backend,
        ctypes_dir=args.ctypes_dir,
        results_dir=args.results_dir,
        seed=args.seed,
    )
