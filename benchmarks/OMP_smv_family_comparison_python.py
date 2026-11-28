"""
Python benchmark for SMV OMP implementations.

Benchmarked variants:
    - Naive OMP
    - OMP with QR_1
    - OMP with QR_2
    - OMP with Chol_1
    - OMP with Chol_2

Expected implementation files inside --impl-dir:
    naive_OMP.py        -> class OMP
    OMP_QR.py           -> classes OMP_QR_1, OMP_QR_2
    OMP_Cholesky.py     -> classes OMP_CHOL_1, OMP_CHOL_2

Example:
    python3 -u benchmarks/OMP_smv_family_comparison_python.py \
        --impl-dir OMP_python_implementation \
        --m 256 \
        --n 1024 \
        --max-sparsity 40 \
        --trials 500 \
        --results-dir results
"""

from __future__ import annotations

import argparse
import importlib
import os
import sys
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Set, Tuple, Type

import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class VariantSpec:
    name: str
    module_name: str
    class_name: str


VARIANTS: List[VariantSpec] = [
    VariantSpec("Naive OMP", "naive_OMP", "OMP"),
    VariantSpec("OMP with QR_1", "OMP_QR", "OMP_QR_1"),
    VariantSpec("OMP with QR_2", "OMP_QR", "OMP_QR_2"),
    VariantSpec("OMP with Chol_1", "OMP_Cholesky", "OMP_CHOL_1"),
    VariantSpec("OMP with Chol_2", "OMP_Cholesky", "OMP_CHOL_2"),
]


def load_variant_classes(impl_dir: str) -> Dict[str, Type]:
    impl_dir_abs = os.path.abspath(impl_dir)
    if not os.path.isdir(impl_dir_abs):
        raise FileNotFoundError(f"Implementation directory not found: {impl_dir_abs}")

    if impl_dir_abs not in sys.path:
        sys.path.insert(0, impl_dir_abs)

    loaded: Dict[str, Type] = {}
    for spec in VARIANTS:
        module = importlib.import_module(spec.module_name)
        cls = getattr(module, spec.class_name)
        loaded[spec.name] = cls

    return loaded


def make_problem(m: int, n: int, k: int, normalize_columns: bool = False) -> Tuple[np.ndarray, np.ndarray, Set[int]]:
    A = np.random.randn(m, n)

    if normalize_columns:
        norms = np.linalg.norm(A, axis=0)
        norms[norms == 0.0] = 1.0
        A = A / norms

    x_true = np.zeros((n, 1))
    support = np.random.choice(n, k, replace=False)
    x_true[support, 0] = np.random.randn(k)

    b = A @ x_true
    return A, b, set(int(i) for i in support)


def run_variant(cls: Type, A: np.ndarray, b: np.ndarray, eps: float, support_size: int) -> Tuple[np.ndarray, np.ndarray, int]:
    model = cls(A, b, eps, support_size)
    x_hat = model.Run()
    support = np.asarray(model.Get_Support(), dtype=np.int32)
    iterations = int(model.Get_Iteration())
    return x_hat, support, iterations


def compare_smv_python(
    m: int,
    n: int,
    max_sparsity: int = 40,
    trials: int = 500,
    eps: float = 0.0,
    impl_dir: str = "OMP_python_implementation",
    results_dir: str = "results",
    seed: Optional[int] = None,
    normalize_columns: bool = False,
) -> None:
    if seed is not None:
        np.random.seed(seed)

    variant_classes = load_variant_classes(impl_dir)
    variant_order = [spec.name for spec in VARIANTS]

    sparsity_levels = list(range(1, max_sparsity, 2))

    average_times: Dict[str, List[float]] = {name: [] for name in variant_order}
    median_times: Dict[str, List[float]] = {name: [] for name in variant_order}
    recovery_rates: Dict[str, List[float]] = {name: [] for name in variant_order}
    avg_iterations_ratio: Dict[str, List[float]] = {name: [] for name in variant_order}

    for k in sparsity_levels:
        print(f"k={k}/{max_sparsity - 1 if max_sparsity % 2 == 0 else max_sparsity - 2}", flush=True)

        trial_times: Dict[str, List[float]] = {name: [] for name in variant_order}
        successful_recoveries: Dict[str, int] = {name: 0 for name in variant_order}
        total_iterations: Dict[str, int] = {name: 0 for name in variant_order}

        for _ in range(trials):
            A, b, support_true = make_problem(m, n, k, normalize_columns=normalize_columns)

            for name in variant_order:
                cls = variant_classes[name]

                start = time.perf_counter()
                _, support_est_array, iterations = run_variant(cls, A, b, eps, k)
                elapsed = time.perf_counter() - start

                support_est = set(int(i) for i in support_est_array)

                trial_times[name].append(elapsed)
                total_iterations[name] += iterations

                if support_true.issubset(support_est):
                    successful_recoveries[name] += 1

        for name in variant_order:
            average_times[name].append(float(np.mean(trial_times[name])))
            median_times[name].append(float(np.median(trial_times[name])))
            recovery_rates[name].append(successful_recoveries[name] / trials)
            avg_iterations_ratio[name].append(total_iterations[name] / (trials * k))

    os.makedirs(results_dir, exist_ok=True)

    fig1, ax1 = plt.subplots(figsize=(11, 6))
    for name in variant_order:
        ax1.plot(sparsity_levels, average_times[name], marker="o", label=name)
    ax1.set_xlabel("Sparsity Level (k)")
    ax1.set_ylabel("Average Time (seconds)")
    ax1.set_title("OMP Time Complexity")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    avg_time_path = os.path.join(results_dir, "OMP_smv_time_complexity_python_average.png")
    fig1.savefig(avg_time_path, dpi=300)

    fig2, ax2 = plt.subplots(figsize=(11, 6))
    for name in variant_order:
        ax2.plot(sparsity_levels, median_times[name], marker="o", label=name)
    ax2.set_xlabel("Sparsity Level (k)")
    ax2.set_ylabel("Median Time (seconds)")
    ax2.set_title("OMP Time Complexity (Python, Median)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    median_time_path = os.path.join(results_dir, "OMP_smv_time_complexity_python_median.png")
    fig2.savefig(median_time_path, dpi=300)

    fig3, ax3 = plt.subplots(figsize=(11, 6))
    for name in variant_order:
        ax3.plot(sparsity_levels, recovery_rates[name], marker="s", label=name)
    ax3.set_xlabel("Sparsity Level (k)")
    ax3.set_ylabel("Support Recovery Rate")
    ax3.set_title("OMP Support Recovery (Python)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    recovery_path = os.path.join(results_dir, "OMP_smv_support_recovery_python.png")
    fig3.savefig(recovery_path, dpi=300)

    fig4, ax4 = plt.subplots(figsize=(11, 6))
    for name in variant_order:
        ax4.plot(sparsity_levels, avg_iterations_ratio[name], marker="^", label=name)
    ax4.set_xlabel("Sparsity Level (k)")
    ax4.set_ylabel("Average Iterations Ratio")
    ax4.set_title("OMP Average Iterations Ratio (Python)")
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    fig4.tight_layout()
    iterations_path = os.path.join(results_dir, "OMP_smv_average_iterations_python.png")
    fig4.savefig(iterations_path, dpi=300)

    print("Saved:")
    print(f"- {avg_time_path}")
    print(f"- {median_time_path}")
    print(f"- {recovery_path}")
    print(f"- {iterations_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark Python SMV OMP implementations: naive, QR1, QR2, Cholesky1, Cholesky2."
    )
    parser.add_argument("--m", type=int, default=256)
    parser.add_argument("--n", type=int, default=1024)
    parser.add_argument("--max-sparsity", type=int, default=40)
    parser.add_argument("--trials", type=int, default=500)
    parser.add_argument("--eps", type=float, default=0.0)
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

    compare_smv_python(
        m=args.m,
        n=args.n,
        max_sparsity=args.max_sparsity,
        trials=args.trials,
        eps=args.eps,
        impl_dir=args.impl_dir,
        results_dir=args.results_dir,
        seed=args.seed,
        normalize_columns=args.normalize_columns,
    )
