import os
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from OMP_python_implementation.OMMP import OMMP
from OMP_python_implementation.OMMP_QR import OMMP as OMMP_QR
from OMP_python_implementation.OMMPMMV import OMMPMMV
from OMP_python_implementation.OMMPMMV_QR import OMMPMMV as OMMPMMV_QR
from OMP_python_implementation.OMPMMV import OMPMMV
from OMP_python_implementation.OMPMMV_QR import OMPMMV as OMPMMV_QR


def _make_problem(m, n, k, num_vectors):
    """Create one MMV sparse recovery instance with shared support."""
    A = np.random.randn(m, n)

    X_true = np.zeros((n, num_vectors))
    support = np.random.choice(n, k, replace=False)
    for i in range(num_vectors):
        X_true[support, i] = np.random.randn(k)

    B = A @ X_true
    return A, B, set(int(i) for i in support)


def compare_ommp_family(
    m,
    n,
    max_sparsity=50,
    num_vectors=8,
    trials=500,
    eps_0=1e-6,
    submatrix_number=1,
):
    """Benchmark MMV support recovery/time for OMMP-family Python implementations."""
    sparsity_levels = list(range(1, max_sparsity, 2))

    variant_order = [
        "OMMP",
        "OMMP_QR",
        "OMPMMV",
        "OMPMMV_QR",
        "OMMPMMV",
        "OMMPMMV_QR",
    ]

    variant_factories = {
        "OMMP": lambda A, B, k: OMMP(A, B, eps_0=eps_0, support_size=k),
        "OMMP_QR": lambda A, B, k: OMMP_QR(A, B, eps_0=eps_0, support_size=k),
        "OMPMMV": lambda A, B, k: OMPMMV(A, B, eps_0=eps_0, support_size=k),
        "OMPMMV_QR": lambda A, B, k: OMPMMV_QR(A, B, eps_0=eps_0, support_size=k),
        "OMMPMMV": lambda A, B, k: OMMPMMV(
            A, B, eps_0=eps_0, support_size=k, submatrix_number=submatrix_number
        ),
        "OMMPMMV_QR": lambda A, B, k: OMMPMMV_QR(
            A, B, eps_0=eps_0, support_size=k, submatrix_number=submatrix_number
        ),
    }

    median_times = {name: [] for name in variant_order}
    recovery_rates = {name: [] for name in variant_order}
    avg_iterations_ratio = {name: [] for name in variant_order}

    for k in sparsity_levels:
        trial_times = {name: [] for name in variant_order}
        successful_recoveries = {name: 0 for name in variant_order}
        total_iterations = {name: 0 for name in variant_order}

        for _ in range(trials):
            A, B, support_true = _make_problem(m, n, k, num_vectors)

            for name in variant_order:
                start = time.time()
                algo = variant_factories[name](A, B, k)
                algo.Run()
                elapsed = time.time() - start

                support_est = set(algo.Get_Support())
                trial_times[name].append(elapsed)
                total_iterations[name] += algo.Get_Iterations()

                if support_true.issubset(support_est):
                    successful_recoveries[name] += 1

        for name in variant_order:
            median_time = float(np.median(trial_times[name]))
            rec = successful_recoveries[name] / trials
            iter_ratio = total_iterations[name] / (trials * k)

            median_times[name].append(median_time)
            recovery_rates[name].append(rec)
            avg_iterations_ratio[name].append(iter_ratio)

 

    os.makedirs("results", exist_ok=True)

    fig1, ax1 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax1.plot(sparsity_levels, median_times[name], marker="o", label=name)
    ax1.set_xlabel("Sparsity Level (k)")
    ax1.set_ylabel("Median Time (seconds)")
    ax1.set_title("OMMP Family Time Complexity (Python, Median)")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    fig1.tight_layout()
    fig1.savefig("results/OMMP_family_time_complexity128_median.png", dpi=300)

    fig2, ax2 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax2.plot(sparsity_levels, recovery_rates[name], marker="s", label=name)
    ax2.set_xlabel("Sparsity Level (k)")
    ax2.set_ylabel("Support Recovery Rate")
    ax2.set_title("OMMP Family Support Recovery (Python)")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    fig2.tight_layout()
    fig2.savefig("results/OMMP_family_support_recovery128.png", dpi=300)

    fig3, ax3 = plt.subplots(figsize=(11, 7))
    for name in variant_order:
        ax3.plot(sparsity_levels, avg_iterations_ratio[name], marker="^", label=name)
    ax3.set_xlabel("Sparsity Level (k)")
    ax3.set_ylabel("Average Iterations Ratio")
    ax3.set_title("OMMP Family Average Iterations Ratio (Python)")
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    fig3.tight_layout()
    fig3.savefig("results/OMMP_family_average_iterations128.png", dpi=300)

    print("Saved:")
    print("- results/OMMP_family_time_complexity128_median.png")
    print("- results/OMMP_family_support_recovery128.png")
    print("- results/OMMP_family_average_iterations128.png")


if __name__ == "__main__":
    compare_ommp_family(
        m=256,
        n=1024,
        max_sparsity=128,
        num_vectors=16,
        trials=500,
        eps_0=1e-6,
        submatrix_number=4,
    )
