"""
CPU-vs-CUDA-vs-HYBRID ctypes timing benchmark for the SMV OMP_QR implementation.

Purpose
-------
Compare three SMV OMP_QR implementations on the exact same generated problems:
    1) C CPU implementation
    2) CUDA implementation
    3) Hybrid-style CUDA implementation

Expected shared libraries:
    build/libOMP_QR.so
    build/libOMP_QR_cuda.so
    build/libOMP_QR_cuda_hybrid.so

All three libraries must expose the same function name:
    OMP_Result* omp_qr_function(double* A, double* b, int m, int n,
                                double epsilon, int max_iterations)

Run example
-----------
nohup python3 -u benchmarks/SMV_OMP_QR_cpu_vs_cuda_hybrid_time_ctypes.py \
  --ctypes-dir build \
  --m 2048 \
  --n 8192 \
  --max-sparsity 128 \
  --trials 100 \
  --seed 42 \
  > smv_hybrid_big.log 2>&1 &

Outputs
-------
Saved under:
    results/C_vs_Cuda/SMV_Hybrid/m{m}_n{n}/

Files:
    SMV_OMP_QR_cpu_vs_cuda_hybrid_time.png
    SMV_OMP_QR_cpu_vs_cuda_hybrid_speedup.png
    SMV_OMP_QR_cpu_vs_cuda_hybrid_time_results.csv
"""

from __future__ import annotations

import argparse
import ctypes as ct
import csv
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np


class OMPResult(ct.Structure):
    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual_energy", ct.c_double),
    ]


DOUBLE_PTR = ct.POINTER(ct.c_double)


@dataclass(frozen=True)
class ImplSpec:
    key: str
    label: str
    library: str
    function: str = "omp_qr_function"


IMPLEMENTATIONS = [
    ImplSpec("cpu", "OMP_QR C", "libOMP_QR.so"),
    ImplSpec("cuda", "OMP_QR CUDA", "libOMP_QR_cuda.so"),
    ImplSpec("hybrid", "OMP_QR Hybrid", "libOMP_QR_cuda_hybrid.so"),
]


class SharedOMPQR:
    def __init__(self, spec: ImplSpec, ctypes_dir: str):
        self.spec = spec
        self.path = os.path.abspath(os.path.join(ctypes_dir, spec.library))
        if not os.path.exists(self.path):
            raise FileNotFoundError(
                f"Missing shared library: {self.path}\n"
                "Build first with `make` or `make hybrid`, and check --ctypes-dir."
            )

        self.lib = ct.CDLL(self.path)
        self.func = getattr(self.lib, spec.function)
        self.func.restype = ct.POINTER(OMPResult)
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

    def run_once(self, A_colmajor: np.ndarray, b_colmajor: np.ndarray, epsilon: float, k: int) -> int:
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

        result_ptr = self.func(
            A_colmajor.ctypes.data_as(DOUBLE_PTR),
            b_flat.ctypes.data_as(DOUBLE_PTR),
            int(m),
            int(n),
            float(epsilon),
            int(k),
        )
        if not bool(result_ptr):
            raise RuntimeError(f"{self.spec.label} returned NULL")

        result = result_ptr.contents
        selected_k = int(result.k)

        if bool(result.x_s):
            self._libc.free(ct.cast(result.x_s, ct.c_void_p))
        if bool(result.support):
            self._libc.free(ct.cast(result.support, ct.c_void_p))
        self._libc.free(ct.cast(result_ptr, ct.c_void_p))

        return selected_k


def make_problem(m: int, n: int, k: int, normalize_columns: bool = False) -> Tuple[np.ndarray, np.ndarray]:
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


def as_colmajor(x: np.ndarray) -> np.ndarray:
    return np.asfortranarray(x, dtype=np.float64)


def time_call(impl: SharedOMPQR, A_c: np.ndarray, b_c: np.ndarray, eps: float, k: int) -> Tuple[float, int]:
    start = time.perf_counter()
    selected_k = impl.run_once(A_c, b_c, eps, k)
    return time.perf_counter() - start, selected_k


def compare_time(
    m: int,
    n: int,
    max_sparsity: int,
    trials: int,
    eps: float,
    ctypes_dir: str,
    results_dir: str,
    seed: Optional[int],
    warmup: int,
    normalize_columns: bool,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    impls = {spec.key: SharedOMPQR(spec, ctypes_dir) for spec in IMPLEMENTATIONS}
    labels = {spec.key: spec.label for spec in IMPLEMENTATIONS}

    sparsity_levels = list(range(1, max_sparsity, 2))
    medians: Dict[str, List[float]] = {key: [] for key in impls}

    if warmup > 0:
        print("Warmup...", flush=True)
        for _ in range(warmup):
            A, b = make_problem(m, n, 1, normalize_columns=normalize_columns)
            A_c = as_colmajor(A)
            b_c = as_colmajor(b)
            for impl in impls.values():
                impl.run_once(A_c, b_c, eps, 1)

    for k in sparsity_levels:
        print(f"k={k}/{sparsity_levels[-1]}", flush=True)
        trial_times: Dict[str, List[float]] = {key: [] for key in impls}

        for _ in range(trials):
            A, b = make_problem(m, n, k, normalize_columns=normalize_columns)
            A_c = as_colmajor(A)
            b_c = as_colmajor(b)

            # Same A and b for C, CUDA, and Hybrid.
            for key, impl in impls.items():
                elapsed, _ = time_call(impl, A_c, b_c, eps, k)
                trial_times[key].append(elapsed)

        for key in impls:
            medians[key].append(float(np.median(trial_times[key])))

    cpu = np.array(medians["cpu"], dtype=float)
    cuda = np.array(medians["cuda"], dtype=float)
    hybrid = np.array(medians["hybrid"], dtype=float)
    speedup_cuda = cpu / cuda
    speedup_hybrid = cpu / hybrid
    hybrid_vs_cuda = cuda / hybrid

    size_dir = os.path.join(results_dir, "C_vs_Cuda", "SMV_Hybrid", f"m{m}_n{n}")
    os.makedirs(size_dir, exist_ok=True)

    # Time plot.
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(sparsity_levels, medians["cpu"], marker="o", linestyle="-", label=labels["cpu"])
    ax.plot(sparsity_levels, medians["cuda"], marker="s", linestyle="--", label=labels["cuda"])
    ax.plot(sparsity_levels, medians["hybrid"], marker="^", linestyle=":", label=labels["hybrid"])
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Median Time (seconds)")
    ax.set_title(f"SMV OMP_QR: C vs CUDA vs Hybrid Median Time (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    time_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_hybrid_time.png")
    fig.savefig(time_path, dpi=300)
    plt.close(fig)

    # Speedup plot.
    fig, ax = plt.subplots(figsize=(11, 7))
    ax.plot(sparsity_levels, speedup_cuda, marker="s", linestyle="--", label="CUDA speedup = C / CUDA")
    ax.plot(sparsity_levels, speedup_hybrid, marker="^", linestyle=":", label="Hybrid speedup = C / Hybrid")
    ax.plot(sparsity_levels, hybrid_vs_cuda, marker="x", linestyle="-.", label="Hybrid vs CUDA = CUDA / Hybrid")
    ax.axhline(1.0, linestyle=":", linewidth=1.5)
    ax.set_xlabel("Sparsity Level (k)")
    ax.set_ylabel("Speedup ratio")
    ax.set_title(f"SMV OMP_QR: Speedup Comparison (m={m}, n={n})")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    speedup_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_hybrid_speedup.png")
    fig.savefig(speedup_path, dpi=300)
    plt.close(fig)

    # CSV.
    csv_path = os.path.join(size_dir, "SMV_OMP_QR_cpu_vs_cuda_hybrid_time_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "sparsity_k",
            "cpu_median_seconds",
            "cuda_median_seconds",
            "hybrid_median_seconds",
            "speedup_cpu_over_cuda",
            "speedup_cpu_over_hybrid",
            "speedup_cuda_over_hybrid",
        ])
        for i, k in enumerate(sparsity_levels):
            writer.writerow([
                k,
                medians["cpu"][i],
                medians["cuda"][i],
                medians["hybrid"][i],
                speedup_cuda[i],
                speedup_hybrid[i],
                hybrid_vs_cuda[i],
            ])

    print("Saved:", flush=True)
    print(f"- {time_path}", flush=True)
    print(f"- {speedup_path}", flush=True)
    print(f"- {csv_path}", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare C, CUDA, and Hybrid SMV OMP_QR implementations through ctypes.")
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=128)
    parser.add_argument("--trials", type=int, default=100)
    parser.add_argument("--eps", type=float, default=1e-6)
    parser.add_argument("--ctypes-dir", default="build")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--normalize-columns", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    compare_time(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        trials=args.trials,
        eps=args.eps,
        ctypes_dir=args.ctypes_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        warmup=args.warmup,
        normalize_columns=args.normalize_columns,
    )
