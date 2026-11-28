import matplotlib.pyplot as plt
import numpy as np
import sys
import os
import time

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from OMP_python_implementation.OMP_QR import OMP_QR_1
from wrappers.omp_qr_c_python import omp_qr_c
from wrappers.omp_qr_cuda_python import omp_qr_cuda

def benchmark_sparsity_evolution(m, n, max_sparsity=None, trials=100, step=5):
    """
    Benchmark OMP implementations across varying sparsity levels.
    Creates graphs showing time complexity and recovery rates vs sparsity.
    
    Parameters:
    -----------
    m : int
        Number of measurements
    n : int
        Dictionary size
    max_sparsity : int
        Maximum sparsity level to test (default: m//2)
    trials : int
        Number of trials per sparsity level
    step : int
        Step size between sparsity levels
    """
    
    if max_sparsity is None:
        max_sparsity = min(m // 2, n // 2)
    
    print(f"Benchmarking with m={m}, n={n}, max_sparsity={max_sparsity}, trials={trials}")
    print("=" * 70)
    
    sparsity_levels = range(step, max_sparsity + 1, step)
    
    # Storage for results
    times_python = []
    times_c = []
    times_cuda = []
    recovery_rates_python = []
    recovery_rates_c = []
    recovery_rates_cuda = []
    
    for k in sparsity_levels:
        print(f"\nTesting sparsity level k={k}...")
        
        total_time_python = 0
        total_time_c = 0
        total_time_cuda = 0
        successful_recoveries_python = 0
        successful_recoveries_c = 0
        successful_recoveries_cuda = 0
        
        for trial in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)
            A = A / np.linalg.norm(A, axis=0)  # Normalize columns
            
            # Generate sparse signal
            x_true = np.zeros(n)
            support_true = np.random.choice(n, k, replace=False)
            x_true[support_true] = np.random.randn(k)
            
            # Generate measurement
            b = A @ x_true
            
            # Test Python implementation
            try:
                start_time = time.time()
                omp_python = OMP_QR_1(A, b.reshape(-1, 1), eps_0=1e-6, support_size=k)
                omp_python.Run()
                total_time_python += time.time() - start_time
                support_python = omp_python.Get_Support()
                if set(support_python) == set(support_true):
                    successful_recoveries_python += 1
            except Exception as e:
                print(f"  Python failed at trial {trial}: {e}")
            
            # Test C implementation
            try:
                start_time = time.time()
                x_c, support_c, k_c, residual_c = omp_qr_c(A, b, epsilon=1e-6, max_iterations=k)
                total_time_c += time.time() - start_time
                if set(support_c) == set(support_true):
                    successful_recoveries_c += 1
            except Exception as e:
                print(f"  C failed at trial {trial}: {e}")
            
            # Test CUDA implementation
            try:
                start_time = time.time()
                x_cuda, support_cuda, k_cuda, residual_cuda = omp_qr_cuda(A, b, epsilon=1e-6, max_iterations=k)
                total_time_cuda += time.time() - start_time
                if set(support_cuda) == set(support_true):
                    successful_recoveries_cuda += 1
            except Exception as e:
                print(f"  CUDA failed at trial {trial}: {e}")
        
        # Compute averages
        avg_time_python = total_time_python / trials
        avg_time_c = total_time_c / trials
        avg_time_cuda = total_time_cuda / trials
        recovery_rate_python = successful_recoveries_python / trials
        recovery_rate_c = successful_recoveries_c / trials
        recovery_rate_cuda = successful_recoveries_cuda / trials
        
        times_python.append(avg_time_python)
        times_c.append(avg_time_c)
        times_cuda.append(avg_time_cuda)
        recovery_rates_python.append(recovery_rate_python)
        recovery_rates_c.append(recovery_rate_c)
        recovery_rates_cuda.append(recovery_rate_cuda)
        
        print(f"  Avg times: Python={avg_time_python:.6f}s, C={avg_time_c:.6f}s, CUDA={avg_time_cuda:.6f}s")
        print(f"  Recovery rates: Python={recovery_rate_python:.2%}, C={recovery_rate_c:.2%}, CUDA={recovery_rate_cuda:.2%}")
    
    # Plot results
    fig1, ax1 = plt.subplots(figsize=(12, 7))
    ax1.plot(sparsity_levels, times_python, label='Python OMP-QR', marker='o', linewidth=2)
    ax1.plot(sparsity_levels, times_c, label='C OMP-QR', marker='s', linewidth=2)
    ax1.plot(sparsity_levels, times_cuda, label='CUDA OMP-QR', marker='^', linewidth=2)
    ax1.set_xlabel('Sparsity Level (k)', fontsize=12)
    ax1.set_ylabel('Average Time (seconds)', fontsize=12)
    ax1.set_title(f'OMP Implementation Time Complexity vs Sparsity\n(m={m}, n={n}, trials={trials})', fontsize=14)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Save time complexity plot
    results_dir = os.path.join(os.path.dirname(__file__), '..', 'results')
    os.makedirs(results_dir, exist_ok=True)
    time_plot_path = os.path.join(results_dir, f'sparsity_time_m{m}_n{n}.png')
    fig1.savefig(time_plot_path, dpi=300, bbox_inches='tight')
    print(f"\nTime complexity plot saved to: {time_plot_path}")
    
    # Plot recovery rates
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    ax2.plot(sparsity_levels, recovery_rates_python, label='Python OMP-QR', marker='o', linewidth=2)
    ax2.plot(sparsity_levels, recovery_rates_c, label='C OMP-QR', marker='s', linewidth=2)
    ax2.plot(sparsity_levels, recovery_rates_cuda, label='CUDA OMP-QR', marker='^', linewidth=2)
    ax2.set_xlabel('Sparsity Level (k)', fontsize=12)
    ax2.set_ylabel('Support Recovery Rate', fontsize=12)
    ax2.set_title(f'OMP Implementation Support Recovery vs Sparsity\n(m={m}, n={n}, trials={trials})', fontsize=14)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim([0, 1.05])
    
    # Save recovery plot
    recovery_plot_path = os.path.join(results_dir, f'sparsity_recovery_m{m}_n{n}.png')
    fig2.savefig(recovery_plot_path, dpi=300, bbox_inches='tight')
    print(f"Recovery rate plot saved to: {recovery_plot_path}")
    
    # Print speedup summary
    print("\n" + "=" * 70)
    print("SPEEDUP SUMMARY:")
    print("=" * 70)
    for i, k in enumerate(sparsity_levels):
        speedup_c = times_python[i] / times_c[i] if times_c[i] > 0 else 0
        speedup_cuda = times_python[i] / times_cuda[i] if times_cuda[i] > 0 else 0
        print(f"k={k:3d}: C speedup = {speedup_c:6.2f}x, CUDA speedup = {speedup_cuda:6.2f}x")

if __name__ == "__main__":
    # High dimension test cases - higher m and n to maintain recovery at same sparsity levels
    # Keeping sparsity up to ~360 but with much larger problem dimensions
    test_configs = [
        {"m": 2048, "n": 8192, "max_sparsity": 360, "trials": 20, "step": 20},
        {"m": 4096, "n": 16384, "max_sparsity": 500, "trials": 15, "step": 25},
        {"m": 1536, "n": 6144, "max_sparsity": 400, "trials": 25, "step": 20},
    ]
    
    # Run benchmark for the first configuration (you can modify or add more)
    config = test_configs[0]  # Start with m=2048, n=8192, up to k=400
    
    print("\n" + "=" * 70)
    print("HIGH DIMENSION SPARSITY BENCHMARK")
    print("=" * 70)
    
    benchmark_sparsity_evolution(**config)
    
    print("\n" + "=" * 70)
    print("BENCHMARK COMPLETE!")
    print("=" * 70)
