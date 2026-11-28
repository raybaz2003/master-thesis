import numpy as np
import time
import sys
import os

# Add the parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wrappers.omp_qr_cuda_python import omp_qr_cuda
from wrappers.omp_qr_c_python import omp_qr_c
from OMP_python_implementation.OMP_QR import omp_qr_python

def generate_test_data(m, n, k_true, noise_level=0.01):
    """Generate test data for OMP."""
    np.random.seed(42)
    
    # Generate random dictionary
    A = np.random.randn(m, n)
    # Normalize columns for better conditioning
    A = A / np.linalg.norm(A, axis=0, keepdims=True)
    
    # Generate sparse signal with controlled magnitude
    x_true = np.zeros(n)
    support_true = np.random.choice(n, k_true, replace=False)
    x_true[support_true] = 5.0 * np.random.randn(k_true)  # Larger coefficients for better SNR
    
    # Generate observation
    b = A @ x_true
    # Add small noise
    if noise_level > 0:
        b += noise_level * np.random.randn(m)
    
    return A, b, x_true, sorted(support_true)

def run_benchmark(m, n, k_true, epsilon=1e-4, max_iterations=None, num_runs=5, skip_python=False):
    """Run benchmark comparing CUDA, C, and Python implementations."""
    if max_iterations is None:
        # Set reasonable max iterations: 2-3x the true sparsity
        max_iterations = min(3 * k_true, min(m, n))
    
    print(f"\n{'='*70}")
    print(f"Benchmark: m={m}, n={n}, k={k_true}, epsilon={epsilon}, max_iter={max_iterations}")
    print(f"{'='*70}")
    
    A, b, x_true, support_true = generate_test_data(m, n, k_true)
    
    results = {}
    
    # Test CUDA implementation
    try:
        print("\n[CUDA QR] Warming up...")
        x_s_cuda, support_cuda, k_cuda, residual_cuda = omp_qr_cuda(A, b, epsilon, max_iterations)
        
        print("[CUDA QR] Benchmarking...")
        times_cuda = []
        for i in range(num_runs):
            start = time.time()
            x_s_cuda, support_cuda, k_cuda, residual_cuda = omp_qr_cuda(A, b, epsilon, max_iterations)
            end = time.time()
            times_cuda.append(end - start)
        
        avg_time_cuda = np.mean(times_cuda)
        std_time_cuda = np.std(times_cuda)
        
        x_full_cuda = np.zeros(n)
        x_full_cuda[support_cuda] = x_s_cuda
        error_cuda = np.linalg.norm(x_full_cuda - x_true)
        
        results['CUDA'] = {
            'time': avg_time_cuda,
            'std': std_time_cuda,
            'iterations': k_cuda,
            'error': error_cuda,
            'residual': np.sqrt(residual_cuda),
            'support': support_cuda
        }
        print(f"[CUDA QR] Time: {avg_time_cuda*1000:.2f} ± {std_time_cuda*1000:.2f} ms")
        print(f"[CUDA QR] Iterations: {k_cuda}, Error: {error_cuda:.6e}")
    except Exception as e:
        print(f"[CUDA QR] Failed: {e}")
    
    # Test C implementation
    try:
        print("\n[C QR] Benchmarking...")
        times_c = []
        for i in range(num_runs):
            start = time.time()
            x_s_c, support_c, k_c, residual_c = omp_qr_c(A, b, epsilon, max_iterations)
            end = time.time()
            times_c.append(end - start)
        
        avg_time_c = np.mean(times_c)
        std_time_c = np.std(times_c)
        
        x_full_c = np.zeros(n)
        x_full_c[support_c] = x_s_c
        error_c = np.linalg.norm(x_full_c - x_true)
        
        results['C'] = {
            'time': avg_time_c,
            'std': std_time_c,
            'iterations': k_c,
            'error': error_c,
            'residual': np.sqrt(residual_c),
            'support': support_c
        }
        print(f"[C QR] Time: {avg_time_c*1000:.2f} ± {std_time_c*1000:.2f} ms")
        print(f"[C QR] Iterations: {k_c}, Error: {error_c:.6e}")
    except Exception as e:
        print(f"[C QR] Failed: {e}")
    
    # Test Python implementation
    if not skip_python:
        try:
            print("\n[Python QR] Benchmarking...")
            times_py = []
            for i in range(num_runs):
                start = time.time()
                x_s_py, support_py, k_py, residual_py = omp_qr_python(A, b, epsilon, max_iterations)
                end = time.time()
                times_py.append(end - start)
        
            avg_time_py = np.mean(times_py)
            std_time_py = np.std(times_py)
            
            x_full_py = np.zeros(n)
            x_full_py[support_py] = x_s_py
            error_py = np.linalg.norm(x_full_py - x_true)
            
            results['Python'] = {
                'time': avg_time_py,
                'std': std_time_py,
                'iterations': k_py,
                'error': error_py,
                'residual': np.sqrt(residual_py),
                'support': support_py
            }
            print(f"[Python QR] Time: {avg_time_py*1000:.2f} ± {std_time_py*1000:.2f} ms")
            print(f"[Python QR] Iterations: {k_py}, Error: {error_py:.6e}")
        except Exception as e:
            print(f"[Python QR] Failed: {e}")
    else:
        print("\n[Python QR] Skipped (too large for Python)")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    if 'CUDA' in results and 'C' in results:
        speedup_c = results['C']['time'] / results['CUDA']['time']
        print(f"CUDA speedup vs C: {speedup_c:.2f}x")
    
    if 'CUDA' in results and 'Python' in results:
        speedup_py = results['Python']['time'] / results['CUDA']['time']
        print(f"CUDA speedup vs Python: {speedup_py:.2f}x")
    
    print(f"\nTrue support: {support_true}")
    
    return results

if __name__ == "__main__":
    print("OMP QR: CUDA vs C vs Python Comparison")
    print("High-Dimensional Tests (where GPU excels)")
    print("="*70)
    
    # Medium problem - controlled sparsity
    run_benchmark(m=500, n=1000, k_true=10, epsilon=1e-3, num_runs=5)
    
    # Large problem - GPU starts to dominate
    run_benchmark(m=1000, n=2000, k_true=15, epsilon=1e-3, num_runs=5)
    
    # Very large problem - GPU sweet spot
    run_benchmark(m=2000, n=5000, k_true=20, epsilon=1e-3, num_runs=3)
    
    # Huge problem - GPU should excel (skip Python - too slow)
    run_benchmark(m=3000, n=8000, k_true=25, epsilon=1e-3, num_runs=3, skip_python=True)
    
    # Extreme problem - maximum GPU advantage (skip Python - too slow)
    print("\n\nExtreme scale test (GPU should be 20-50x faster than C):")
    run_benchmark(m=5000, n=10000, k_true=30, epsilon=1e-3, num_runs=2, skip_python=True)
