"""
Python benchmark: SMV QR baseline vs MMV QR variants.

Goal
----
Compare only QR-based strategies:
    - SMV_QR_scaled baseline: uses one OMP_QR_1 recovery curve, and scales its time by L
    - OMMP_QR: multi-atom selection, one best atom per vector at each iteration
    - OMPMMV_QR: strict MMV joint-support selection, one atom per iteration
    - OMMPMMV_QR: hybrid grouping strategy, one atom per group at each iteration

Metrics
-------
    1) Median time complexity
    2) Speedup relative to scaled SMV_QR baseline
       speedup = median_time(SMV_QR_scaled) / median_time(method)
    3) Support recovery rate

This benchmark is intended to be run several times with different --num-vectors
to study how the number of measurement vectors affects time and recovery.

Example
-------
python3 -u benchmarks/SMV_vs_MMV_QR_python.py \
    --m 256 \
    --n 1024 \
    --max-sparsity 128 \
    --num-vectors 16 \
    --submatrix-number 4 \
    --trials 200 \
    --impl-dir OMP_python_implementation \
    --results-dir results/SMV_vs_MMV_QR
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import matplotlib.pyplot as plt
import numpy as np


# -----------------------------------------------------------------------------
# Utility
# -----------------------------------------------------------------------------

def add_impl_dir_to_path(impl_dir: str) -> None:
    impl_dir_abs = os.path.abspath(impl_dir)
    if not os.path.isdir(impl_dir_abs):
        raise FileNotFoundError(f"Implementation directory not found: {impl_dir_abs}")
    if impl_dir_abs not in sys.path:
        sys.path.insert(0, impl_dir_abs)


def load_smv_qr_class(impl_dir: str):
    """
    Load the user's Python SMV QR implementation:
        OMP_python_implementation/OMP_QR.py -> OMP_QR_1
    """
    add_impl_dir_to_path(impl_dir)
    module = importlib.import_module("OMP_QR")
    return getattr(module, "OMP_QR_1")


def make_mmv_problem(
    m: int,
    n: int,
    k: int,
    num_vectors: int,
    normalize_columns: bool = False,
) -> Tuple[np.ndarray, np.ndarray, Set[int]]:
    """
    Create one MMV sparse recovery instance with shared support:
        Y = A X
    """
    A = np.random.randn(m, n)

    if normalize_columns:
        norms = np.linalg.norm(A, axis=0)
        norms[norms == 0.0] = 1.0
        A = A / norms

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)

    for ell in range(num_vectors):
        X_true[support, ell] = np.random.randn(k)

    Y = A @ X_true
    return A, Y, set(int(i) for i in support)


def atom_norms(A: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(A, axis=0)
    norms[norms == 0.0] = 1.0
    return norms


def qr_solve(A_S: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """
    Solve min_X ||Y - A_S X||_F using QR.
    Falls back to lstsq if the triangular solve is singular.
    """
    if A_S.shape[1] == 0:
        return np.zeros((0, Y.shape[1]))

    try:
        Q, R = np.linalg.qr(A_S, mode="reduced")
        return np.linalg.solve(R, Q.T @ Y)
    except np.linalg.LinAlgError:
        return np.linalg.lstsq(A_S, Y, rcond=None)[0]


def support_success(true_support: Set[int], estimated_support: Sequence[int]) -> bool:
    """
    Same convention as the previous benchmarks:
    success if all true atoms are included in the estimated support.
    """
    return true_support.issubset(set(int(i) for i in estimated_support))


# -----------------------------------------------------------------------------
# SMV QR independent baseline
# -----------------------------------------------------------------------------

def run_smv_qr_single_vector(
    smv_qr_cls,
    A: np.ndarray,
    y: np.ndarray,
    eps: float,
    support_size: int,
) -> Tuple[List[int], int]:
    """
    Run SMV OMP_QR_1 on one vector only.

    Recovery is measured from this single-vector run, so changing L does not
    affect the SMV support recovery definition. For timing, the measured
    single-vector time is multiplied by L in the benchmark loop.
    """
    b = y.reshape(-1, 1)
    model = smv_qr_cls(A, b, eps, support_size)
    model.Run()
    support = [int(i) for i in model.Get_Support()]
    iterations = int(model.Get_Iteration())
    return support, iterations


# -----------------------------------------------------------------------------
# MMV QR variants
# -----------------------------------------------------------------------------

def run_ompmmv_qr(
    A: np.ndarray,
    Y: np.ndarray,
    eps: float,
    support_size: int,
) -> Tuple[List[int], int]:
    """
    Strict OMP-MMV QR:
    select one atom per iteration by aggregated row norm of A^T R.
    """
    m, n = A.shape
    norms = atom_norms(A)

    R = Y.copy()
    support: List[int] = []
    support_set: Set[int] = set()
    iterations = 0

    while float(np.sum(R * R)) > eps and len(support) < support_size:
        C = (A.T @ R) / norms[:, None]
        scores = np.linalg.norm(C, axis=1)

        if support:
            scores[support] = 0.0

        j = int(np.argmax(scores))
        if j in support_set:
            break

        support.append(j)
        support_set.add(j)

        A_S = A[:, support]
        X_S = qr_solve(A_S, Y)
        R = Y - A_S @ X_S

        iterations += 1

    return support, iterations


def run_ommp_qr(
    A: np.ndarray,
    Y: np.ndarray,
    eps: float,
    support_size: int,
) -> Tuple[List[int], int]:
    """
    OMMP QR:
    at each iteration, each vector proposes its best atom independently.
    The union of proposed atoms is added to the support.
    """
    m, n = A.shape
    norms = atom_norms(A)

    R = Y.copy()
    support: List[int] = []
    support_set: Set[int] = set()
    iterations = 0

    while float(np.sum(R * R)) > eps and len(support) < support_size:
        C = np.abs((A.T @ R) / norms[:, None])

        if support:
            C[support, :] = 0.0

        # One best atom per measurement vector.
        candidates = [int(np.argmax(C[:, ell])) for ell in range(Y.shape[1])]

        # Remove duplicates and already selected atoms while preserving order.
        new_atoms: List[int] = []
        for j in candidates:
            if j not in support_set and j not in new_atoms:
                new_atoms.append(j)

        if not new_atoms:
            break

        remaining = support_size - len(support)
        support.extend(new_atoms[:remaining])
        support_set.update(new_atoms[:remaining])

        A_S = A[:, support]
        X_S = qr_solve(A_S, Y)
        R = Y - A_S @ X_S

        iterations += 1

    return support, iterations


def run_ommpmmv_qr(
    A: np.ndarray,
    Y: np.ndarray,
    eps: float,
    support_size: int,
    submatrix_number: int,
) -> Tuple[List[int], int]:
    """
    Hybrid OMMP-MMV QR:
    partition the measurement vectors into groups, then select one atom per group
    using an MMV row-norm criterion.
    """
    m, n = A.shape
    num_vectors = Y.shape[1]
    norms = atom_norms(A)

    submatrix_number = max(1, min(int(submatrix_number), num_vectors))
    groups = np.array_split(np.arange(num_vectors), submatrix_number)

    R = Y.copy()
    support: List[int] = []
    support_set: Set[int] = set()
    iterations = 0

    while float(np.sum(R * R)) > eps and len(support) < support_size:
        new_atoms: List[int] = []

        for group in groups:
            R_g = R[:, group]
            C_g = (A.T @ R_g) / norms[:, None]
            scores = np.linalg.norm(C_g, axis=1)

            if support:
                scores[support] = 0.0
            if new_atoms:
                scores[new_atoms] = 0.0

            j = int(np.argmax(scores))
            if j not in support_set and j not in new_atoms:
                new_atoms.append(j)

        if not new_atoms:
            break

        remaining = support_size - len(support)
        support.extend(new_atoms[:remaining])
        support_set.update(new_atoms[:remaining])

        A_S = A[:, support]
        X_S = qr_solve(A_S, Y)
        R = Y - A_S @ X_S

        iterations += 1

    return support, iterations


# -----------------------------------------------------------------------------
# Benchmark
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class MethodSpec:
    name: str


METHODS = [
    MethodSpec("SMV_QR_scaled"),
    MethodSpec("OMMP_QR"),
    MethodSpec("OMPMMV_QR"),
    MethodSpec("OMMPMMV_QR"),
]


def compare_smv_vs_mmv_qr_python(
    m: int,
    n: int,
    max_sparsity: int = 128,
    num_vectors: int = 16,
    trials: int = 200,
    eps: float = 0.0,
    submatrix_number: int = 4,
    impl_dir: str = "OMP_python_implementation",
    results_dir: str = "results",
    seed: Optional[int] = None,
    normalize_columns: bool = False,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    smv_qr_cls = load_smv_qr_class(impl_dir)

    sparsity_levels = list(range(1, max_sparsity, 2))
    method_order = [m.name for m in METHODS]

    median_times: Dict[str, List[float]] = {name: [] for name in method_order}
    recovery_rates: Dict[str, List[float]] = {name: [] for name in method_order}
    speedups: Dict[str, List[float]] = {name: [] for name in method_order}

    for k in sparsity_levels:
        print(f"k={k}/{max_sparsity - 1 if max_sparsity % 2 == 0 else max_sparsity - 2}", flush=True)

        trial_times: Dict[str, List[float]] = {name: [] for name in method_order}
        successful_recoveries: Dict[str, int] = {name: 0 for name in method_order}

        for _ in range(trials):
            A, Y, support_true = make_mmv_problem(
                m=m,
                n=n,
                k=k,
                num_vectors=num_vectors,
                normalize_columns=normalize_columns,
            )

            # Corrected SMV baseline:
            # recovery = OMP_QR on ONE vector
            # time     = L * time(OMP_QR on ONE vector)
            y0 = Y[:, 0]
            start = time.perf_counter()
            support_est, _ = run_smv_qr_single_vector(smv_qr_cls, A, y0, eps, k)
            single_elapsed = time.perf_counter() - start
            scaled_elapsed = num_vectors * single_elapsed

            trial_times["SMV_QR_scaled"].append(scaled_elapsed)
            if support_success(support_true, support_est):
                successful_recoveries["SMV_QR_scaled"] += 1

            # OMMP_QR.
            start = time.perf_counter()
            support_est, _ = run_ommp_qr(A, Y, eps, k)
            elapsed = time.perf_counter() - start
            trial_times["OMMP_QR"].append(elapsed)
            if support_success(support_true, support_est):
                successful_recoveries["OMMP_QR"] += 1

            # OMPMMV_QR.
            start = time.perf_counter()
            support_est, _ = run_ompmmv_qr(A, Y, eps, k)
            elapsed = time.perf_counter() - start
            trial_times["OMPMMV_QR"].append(elapsed)
            if support_success(support_true, support_est):
                successful_recoveries["OMPMMV_QR"] += 1

            # OMMPMMV_QR.
            start = time.perf_counter()
            support_est, _ = run_ommpmmv_qr(A, Y, eps, k, submatrix_number)
            elapsed = time.perf_counter() - start
            trial_times["OMMPMMV_QR"].append(elapsed)
            if support_success(support_true, support_est):
                successful_recoveries["OMMPMMV_QR"] += 1

        for name in method_order:
            median_times[name].append(float(np.median(trial_times[name])))
            recovery_rates[name].append(successful_recoveries[name] / trials)

        # Speedup relative to independent SMV QR baseline.
        baseline = median_times["SMV_QR_scaled"][-1]
        for name in method_order:
            method_time = median_times[name][-1]
            speedups[name].append(baseline / method_time if method_time > 0 else np.nan)

    out_dir = os.path.join(results_dir, "SMV_vs_MMV", f"L_{num_vectors}")
    os.makedirs(out_dir, exist_ok=True)

    # -------------------------------------------------------------------------
    # Median time complexity
    # -------------------------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(11, 6))
    for name in method_order:
        ax1.plot(sparsity_levels, median_times[name], marker="o", label=name)

    ax1.set_xlabel("Sparsity Level (k)")
    ax1.set_ylabel("Median Time (seconds)")
    ax1.set_title(f"SMV QR vs MMV QR Time Complexity (L={num_vectors})")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()

    time_path = os.path.join(out_dir, f"smv_vs_mmv_qr_time_L{num_vectors}.png")
    fig1.savefig(time_path, dpi=300)

    # -------------------------------------------------------------------------
    # Speedup over SMV QR independent baseline
    # -------------------------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(11, 6))
    for name in method_order:
        ax2.plot(sparsity_levels, speedups[name], marker="^", label=name)

    ax2.axhline(1.0, linestyle="--", linewidth=1.0)
    ax2.set_xlabel("Sparsity Level (k)")
    ax2.set_ylabel("Speedup over scaled SMV QR baseline")
    ax2.set_title(f"Speedup Relative to Scaled SMV QR Baseline (L={num_vectors})")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()

    speedup_path = os.path.join(out_dir, f"smv_vs_mmv_qr_speedup_L{num_vectors}.png")
    fig2.savefig(speedup_path, dpi=300)

    # -------------------------------------------------------------------------
    # Support recovery rate
    # -------------------------------------------------------------------------
    fig3, ax3 = plt.subplots(figsize=(11, 6))
    for name in method_order:
        ax3.plot(sparsity_levels, recovery_rates[name], marker="s", label=name)

    ax3.set_xlabel("Sparsity Level (k)")
    ax3.set_ylabel("Support Recovery Rate")
    ax3.set_title(f"SMV QR vs MMV QR Support Recovery (L={num_vectors})")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()

    recovery_path = os.path.join(out_dir, f"smv_vs_mmv_qr_recovery_L{num_vectors}.png")
    fig3.savefig(recovery_path, dpi=300)

    # -------------------------------------------------------------------------
    # CSV output
    # -------------------------------------------------------------------------
    csv_path = os.path.join(out_dir, f"smv_vs_mmv_qr_results_L{num_vectors}.csv")
    with open(csv_path, "w", encoding="utf-8") as f:
        f.write("k,method,median_time,recovery_rate,speedup_over_scaled_smv_qr\\n")
        for i, k in enumerate(sparsity_levels):
            for name in method_order:
                f.write(
                    f"{k},{name},{median_times[name][i]},"
                    f"{recovery_rates[name][i]},{speedups[name][i]}\\n"
                )

    print("Saved:")
    print(f"- {time_path}")
    print(f"- {speedup_path}")
    print(f"- {recovery_path}")
    print(f"- {csv_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare scaled SMV QR baseline with MMV QR variants."
    )
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=128)
    parser.add_argument("--num-vectors", type=int, default=16)
    parser.add_argument("--trials", type=int, default=200)
    parser.add_argument("--eps", type=float, default=0.0)
    parser.add_argument("--submatrix-number", type=int, default=4)
    parser.add_argument("--impl-dir", default="OMP_python_implementation")
    parser.add_argument("--results-dir", default="results")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument(
        "--normalize-columns",
        action="store_true",
        help="Normalize dictionary columns during problem generation.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    compare_smv_vs_mmv_qr_python(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        num_vectors=args.num_vectors,
        trials=args.trials,
        eps=args.eps,
        submatrix_number=args.submatrix_number,
        impl_dir=args.impl_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        normalize_columns=args.normalize_columns,
    )
