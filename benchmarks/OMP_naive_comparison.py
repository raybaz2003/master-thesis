#!/usr/bin/env python3
"""
Performance Benchmark: OMP Naive implementations 
Compares CUDA vs C vs Python on various problem sizes.
"""

import numpy as np
import time
import sys
import os

# Add the parent directory to the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wrappers.omp_naive_cuda_python import omp_naive_cuda
from wrappers.omp_naive_c_python import lib as c_lib
from OMP_python_implementation.naive_OMP import OMP as naive_OMP_class
from ctypes import POINTER, c_double, c_int
import ctypes

def omp_naive_c_wrapper(A, b, epsilon, max_iterations):
    """Wrapper for C implementation."""
    A_fortran = np.asfortranarray(A, dtype=np.float64)
    A_c = A_fortran.ctypes.data_as(POINTER(c_double))
    
    if b.ndim == 2:
        b = b.flatten()
    b_c = b.astype(np.float64).ctypes.data_as(POINTER(c_double))
    
    m, n = A.shape
    
    result_c = c_lib.omp_naive_function(A_c, b_c, m, n, epsilon, max_iterations)
    
    k = result_c.contents.k
    support = np.array([result_c.contents.support[i] for i in range(k)])
    x_s = np.array([result_c.contents.x_s[i] for i in range(k)])
    residual_norm = result_c.contents.residual_norm
    
    return x_s, support, k, residual_norm

def omp_naive_python_wrapper(A, b, epsilon, max_iterations):
    """Wrapper for Python implementation."""
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    
    omp = naive_OMP_class(A, b, eps_0=epsilon, support_size=max_iterations)
    x_full = omp.Run()
    support = omp.Get_Support()
    
    x_s = x_full[support].flatten()
    k = len(support)
    residual_norm = np.linalg.norm(omp.r)
    
    return x_s, support, k, residual_norm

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
    x_true[support_true] = 5.0 * np.random.randn(k_true)
    
    # Generate observation
    b = A @ x_true
    # Add small noise
    if noise_level > 0:
        b += noise_level * np.random.randn(m)
    
    return A, b, x_true, sorted(support_true)

def run_benchmark(m, n, k_true, epsilon=1e-4, max_iterations=None, num_runs=5, skip_python=False):
    """Run benchmark comparing CUDA, C, and Python implementations."""
    if max_iterations is None:
        max_iterations = min(3 * k_true, min(m, n))
    
    print(f"\n{'='*70}")
    print(f"Benchmark: m={m}, n={n}, k={k_true}, epsilon={epsilon}, max_iter={max_iterations}")
    print(f"{'='*70}")
    
    A, b, x_true, support_true = generate_test_data(m, n, k_true)
    
    results = {}
    
    # Test CUDA implementation
    try:
        print("\n[CUDA Naive] Warming up...")
        x_s_cuda, support_cuda, k_cuda, residual_cuda = omp_naive_cuda(A, b, epsilon, max_iterations)
        
        print("[CUDA Naive] Benchmarking...")
        times_cuda = []
        for i in range(num_runs):
            start = time.time()
            x_s_cuda, support_cuda, k_cuda, residual_cuda = omp_naive_cuda(A, b, epsilon, max_iterations)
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
            'residual': residual_cuda,
            'support': support_cuda
        }
        print(f"[CUDA Naive] Time: {avg_time_cuda*1000:.2f} ± {std_time_cuda*1000:.2f} ms")
        print(f"[CUDA Naive] Iterations: {k_cuda}, Error: {error_cuda:.6e}")
    except Exception as e:
        print(f"[CUDA Naive] Failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test C implementation
    try:
        print("\n[C Naive] Benchmarking...")
        times_c = []
        for i in range(num_runs):
            start = time.time()
            x_s_c, support_c, k_c, residual_c = omp_naive_c_wrapper(A, b, epsilon, max_iterations)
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
            'residual': residual_c,
            'support': support_c
        }
        print(f"[C Naive] Time: {avg_time_c*1000:.2f} ± {std_time_c*1000:.2f} ms")
        print(f"[C Naive] Iterations: {k_c}, Error: {error_c:.6e}")
    except Exception as e:
        print(f"[C Naive] Failed: {e}")
        import traceback
        traceback.print_exc()
    
    # Test Python implementation
    if not skip_python:
        try:
            print("\n[Python Naive] Benchmarking...")
            times_py = []
            for i in range(num_runs):
                start = time.time()
                x_s_py, support_py, k_py, residual_py = omp_naive_python_wrapper(A, b, epsilon, max_iterations)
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
                'residual': residual_py,
                'support': support_py
            }
            print(f"[Python Naive] Time: {avg_time_py*1000:.2f} ± {std_time_py*1000:.2f} ms")
            print(f"[Python Naive] Iterations: {k_py}, Error: {error_py:.6e}")
        except Exception as e:
            print(f"[Python Naive] Failed: {e}")
            import traceback
            traceback.print_exc()
    else:
        print("\n[Python Naive] Skipped (too large for Python)")
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    
    if 'CUDA' in results and 'C' in results:
        speedup_c = results['C']['time'] / results['CUDA']['time']
        print(f"CUDA speedup vs C: {speedup_c:.2f}x")
        if speedup_c > 1:
            print(f"  ✓ CUDA is {speedup_c:.2f}x FASTER than C")
        else:
            print(f"  ⚠ C is {1/speedup_c:.2f}x faster than CUDA")
    
    if 'CUDA' in results and 'Python' in results:
        speedup_py = results['Python']['time'] / results['CUDA']['time']
        print(f"CUDA speedup vs Python: {speedup_py:.2f}x")
        if speedup_py > 1:
            print(f"  ✓ CUDA is {speedup_py:.2f}x FASTER than Python")
    
    if 'C' in results and 'Python' in results:
        speedup_c_py = results['Python']['time'] / results['C']['time']
        print(f"C speedup vs Python: {speedup_c_py:.2f}x")
    
    print(f"\nTrue support: {support_true}")
    
    # Verify all implementations found the same solution
    if len(results) >= 2:
        supports = [tuple(sorted(r['support'])) for r in results.values()]
        if len(set(supports)) == 1:
            print("✓ All implementations found the SAME support!")
        else:
            print("⚠ Different implementations found DIFFERENT supports")
    
    return results

if __name__ == "__main__":
    print("="*70)
    print("OMP NAIVE: CUDA vs C vs Python Performance Comparison")
    print("="*70)
    
    all_results = []
    
    # Small problem - baseline
    print("\n" + "="*70)
    print("SMALL PROBLEM")
    print("="*70)
    r1 = run_benchmark(m=100, n=200, k_true=5, epsilon=1e-4, num_runs=10)
    all_results.append(('Small (100x200, k=5)', r1))
    
    # Medium problem - controlled sparsity
    print("\n" + "="*70)
    print("MEDIUM PROBLEM")
    print("="*70)
    r2 = run_benchmark(m=500, n=1000, k_true=10, epsilon=1e-3, num_runs=5)
    all_results.append(('Medium (500x1000, k=10)', r2))
    
    # Large problem - GPU starts to dominate
    print("\n" + "="*70)
    print("LARGE PROBLEM")
    print("="*70)
    r3 = run_benchmark(m=1000, n=2000, k_true=15, epsilon=1e-3, num_runs=5)
    all_results.append(('Large (1000x2000, k=15)', r3))
    
    # Very large problem - GPU sweet spot
    print("\n" + "="*70)
    print("VERY LARGE PROBLEM")
    print("="*70)
    r4 = run_benchmark(m=2000, n=5000, k_true=20, epsilon=1e-3, num_runs=3)
    all_results.append(('Very Large (2000x5000, k=20)', r4))
    
    # Huge problem - GPU should excel (skip Python - too slow)
    print("\n" + "="*70)
    print("HUGE PROBLEM (No Python)")
    print("="*70)
    r5 = run_benchmark(m=3000, n=8000, k_true=25, epsilon=1e-3, num_runs=3, skip_python=True)
    all_results.append(('Huge (3000x8000, k=25)', r5))
    
    # Extreme problem (skip Python)
    print("\n" + "="*70)
    print("EXTREME PROBLEM (No Python)")
    print("="*70)
    r6 = run_benchmark(m=5000, n=10000, k_true=30, epsilon=1e-3, num_runs=2, skip_python=True)
    all_results.append(('Extreme (5000x10000, k=30)', r6))
    
    # Final Summary Table
    print("\n" + "="*70)
    print("FINAL PERFORMANCE SUMMARY")
    print("="*70)
    
    print(f"\n{'Problem':<30} {'CUDA (ms)':<15} {'C (ms)':<15} {'Python (ms)':<15} {'Speedup (C)':<15} {'Speedup (Py)':<15}")
    print("-" * 115)
    
    for name, results in all_results:
        cuda_time = results.get('CUDA', {}).get('time', None)
        c_time = results.get('C', {}).get('time', None)
        py_time = results.get('Python', {}).get('time', None)
        
        cuda_str = f"{cuda_time*1000:.2f}" if cuda_time else "N/A"
        c_str = f"{c_time*1000:.2f}" if c_time else "N/A"
        py_str = f"{py_time*1000:.2f}" if py_time else "N/A"
        
        speedup_c = f"{c_time/cuda_time:.2f}x" if (cuda_time and c_time) else "N/A"
        speedup_py = f"{py_time/cuda_time:.2f}x" if (cuda_time and py_time) else "N/A"
        
        print(f"{name:<30} {cuda_str:<15} {c_str:<15} {py_str:<15} {speedup_c:<15} {speedup_py:<15}")
    
    print("\n" + "="*70)
    print("CONCLUSION")
    print("="*70)
    
    # Analyze trends
    cuda_vs_c = []
    for name, results in all_results:
        if 'CUDA' in results and 'C' in results:
            speedup = results['C']['time'] / results['CUDA']['time']
            cuda_vs_c.append(speedup)
    
    if cuda_vs_c:
        avg_speedup = np.mean(cuda_vs_c)
        max_speedup = np.max(cuda_vs_c)
        
        if avg_speedup > 1:
            print(f"✓ CUDA is on average {avg_speedup:.2f}x FASTER than C")
            print(f"✓ Maximum speedup: {max_speedup:.2f}x")
            print(f"\nCUDA implementation shows SIGNIFICANT performance gains!")
        else:
            print(f"⚠ C is on average {1/avg_speedup:.2f}x faster than CUDA")
            print(f"  This may be due to GPU overhead for small problems")
        
        # Check if speedup increases with problem size
        if len(cuda_vs_c) >= 3 and cuda_vs_c[-1] > cuda_vs_c[0]:
            print(f"\n✓ CUDA advantage INCREASES with problem size")
            print(f"  (from {cuda_vs_c[0]:.2f}x to {cuda_vs_c[-1]:.2f}x)")
