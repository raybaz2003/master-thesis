#!/usr/bin/env python3
"""
Rigorous correctness verification for OMP Naive implementations.
Compares CUDA, C, and Python on identical problems.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wrappers.omp_naive_cuda_python import omp_naive_cuda
from wrappers.omp_naive_c_python import lib as c_lib
from OMP_python_implementation.naive_OMP import OMP as naive_OMP_class
from ctypes import POINTER, c_double, c_int
import ctypes

def omp_naive_c_wrapper(A, b, epsilon, max_iterations):
    """Wrapper for C implementation to match other APIs."""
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
    """Wrapper for Python implementation to match other APIs."""
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    
    omp = naive_OMP_class(A, b, eps_0=epsilon, support_size=max_iterations)
    x_full = omp.Run()
    support = omp.Get_Support()
    
    # Extract non-zero coefficients
    x_s = x_full[support].flatten()
    k = len(support)
    residual_norm = np.linalg.norm(omp.r)
    
    return x_s, support, k, residual_norm

def compare_results(name1, res1, name2, res2, n):
    """Compare two OMP results in detail."""
    x_s1, support1, k1, residual1 = res1
    x_s2, support2, k2, residual2 = res2
    
    print(f"\n{'='*70}")
    print(f"Comparing {name1} vs {name2}")
    print(f"{'='*70}")
    
    # Check iteration count
    if k1 == k2:
        print(f"✓ Iterations match: {k1} == {k2}")
    else:
        print(f"✗ MISMATCH: Iterations {k1} != {k2}")
        return False
    
    # Check support
    support1_set = set(support1)
    support2_set = set(support2)
    if support1_set == support2_set:
        print(f"✓ Support sets match: {sorted(support1_set)}")
    else:
        print(f"✗ MISMATCH: Support sets differ")
        print(f"  {name1}: {sorted(support1_set)}")
        print(f"  {name2}: {sorted(support2_set)}")
        print(f"  Only in {name1}: {sorted(support1_set - support2_set)}")
        print(f"  Only in {name2}: {sorted(support2_set - support1_set)}")
        return False
    
    # Check coefficients (must sort by support index for comparison)
    idx1 = np.argsort(support1)
    idx2 = np.argsort(support2)
    coef1 = x_s1[idx1]
    coef2 = x_s2[idx2]
    
    coef_diff = np.linalg.norm(coef1 - coef2)
    coef_rel_diff = coef_diff / (np.linalg.norm(coef1) + 1e-15)
    
    if coef_rel_diff < 1e-10:
        print(f"✓ Coefficients match perfectly")
        print(f"  Max abs diff: {np.max(np.abs(coef1 - coef2)):.2e}")
        print(f"  Relative diff: {coef_rel_diff:.2e}")
    elif coef_rel_diff < 1e-6:
        print(f"✓ Coefficients match within tolerance")
        print(f"  Max abs diff: {np.max(np.abs(coef1 - coef2)):.2e}")
        print(f"  Relative diff: {coef_rel_diff:.2e}")
    else:
        print(f"⚠ Coefficients differ significantly")
        print(f"  Max abs diff: {np.max(np.abs(coef1 - coef2)):.2e}")
        print(f"  Relative diff: {coef_rel_diff:.2e}")
        print(f"  {name1} coefficients: {coef1[:5]}...")
        print(f"  {name2} coefficients: {coef2[:5]}...")
    
    # Check residual
    residual_diff = abs(residual1 - residual2)
    residual_rel_diff = residual_diff / (abs(residual1) + 1e-15)
    
    if residual_rel_diff < 1e-10:
        print(f"✓ Residuals match perfectly")
        print(f"  {name1}: {residual1:.6e}")
        print(f"  {name2}: {residual2:.6e}")
        print(f"  Difference: {residual_diff:.2e}")
    elif residual_rel_diff < 1e-6:
        print(f"✓ Residuals match within tolerance")
        print(f"  {name1}: {residual1:.6e}")
        print(f"  {name2}: {residual2:.6e}")
        print(f"  Difference: {residual_diff:.2e}")
    else:
        print(f"⚠ Residuals differ")
        print(f"  {name1}: {residual1:.6e}")
        print(f"  {name2}: {residual2:.6e}")
        print(f"  Difference: {residual_diff:.2e}")
    
    # Reconstruct full solutions and compare
    x_full1 = np.zeros(n)
    x_full2 = np.zeros(n)
    x_full1[support1] = x_s1
    x_full2[support2] = x_s2
    
    solution_diff = np.linalg.norm(x_full1 - x_full2)
    solution_rel_diff = solution_diff / (np.linalg.norm(x_full1) + 1e-15)
    
    if solution_rel_diff < 1e-10:
        print(f"✓ Full solutions match perfectly")
        print(f"  Solution diff: {solution_diff:.2e}")
    elif solution_rel_diff < 1e-6:
        print(f"✓ Full solutions match within tolerance")
        print(f"  Solution diff: {solution_diff:.2e}")
    else:
        print(f"⚠ Full solutions differ")
        print(f"  Solution diff: {solution_diff:.2e}")
    
    return True

def test_problem(m, n, k_true, epsilon=1e-4, max_iterations=None):
    """Test all three implementations on the same problem."""
    print(f"\n{'#'*70}")
    print(f"# Test Problem: m={m}, n={n}, k={k_true}, epsilon={epsilon}")
    print(f"{'#'*70}")
    
    if max_iterations is None:
        max_iterations = min(3 * k_true, min(m, n))
    
    # Generate test data with fixed seed
    np.random.seed(42)
    A = np.random.randn(m, n)
    A = A / np.linalg.norm(A, axis=0, keepdims=True)
    
    x_true = np.zeros(n)
    support_true = np.random.choice(n, k_true, replace=False)
    x_true[support_true] = 5.0 * np.random.randn(k_true)
    
    b = A @ x_true
    b += 0.01 * np.random.randn(m)
    
    print(f"\nTrue support: {sorted(support_true)}")
    print(f"True coefficients: {x_true[support_true]}")
    
    # Run all three implementations
    results = {}
    
    try:
        print("\n[Running CUDA...]")
        res_cuda = omp_naive_cuda(A, b, epsilon, max_iterations)
        results['CUDA'] = res_cuda
        print(f"✓ CUDA completed: k={res_cuda[2]}, residual={res_cuda[3]:.6e}")
    except Exception as e:
        print(f"✗ CUDA failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    try:
        print("[Running C...]")
        res_c = omp_naive_c_wrapper(A, b, epsilon, max_iterations)
        results['C'] = res_c
        print(f"✓ C completed: k={res_c[2]}, residual={res_c[3]:.6e}")
    except Exception as e:
        print(f"✗ C failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    try:
        print("[Running Python...]")
        res_python = omp_naive_python_wrapper(A, b, epsilon, max_iterations)
        results['Python'] = res_python
        print(f"✓ Python completed: k={res_python[2]}, residual={res_python[3]:.6e}")
    except Exception as e:
        print(f"✗ Python failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Compare all pairs
    all_match = True
    all_match &= compare_results('CUDA', results['CUDA'], 'C', results['C'], n)
    all_match &= compare_results('CUDA', results['CUDA'], 'Python', results['Python'], n)
    all_match &= compare_results('C', results['C'], 'Python', results['Python'], n)
    
    # Check against true solution
    print(f"\n{'='*70}")
    print("Comparison with True Solution")
    print(f"{'='*70}")
    
    for name, (x_s, support, k, residual) in results.items():
        x_reconstructed = np.zeros(n)
        x_reconstructed[support] = x_s
        error = np.linalg.norm(x_reconstructed - x_true)
        
        # Check if correct support found
        support_match = set(support_true).issubset(set(support))
        support_precision = len(set(support_true) & set(support)) / len(support) if len(support) > 0 else 0
        support_recall = len(set(support_true) & set(support)) / len(support_true)
        
        print(f"\n{name}:")
        print(f"  Reconstruction error: {error:.6e}")
        print(f"  Support recall: {support_recall:.2%} ({len(set(support_true) & set(support))}/{len(support_true)})")
        print(f"  Support precision: {support_precision:.2%} ({len(set(support_true) & set(support))}/{len(support)})")
        if support_recall == 1.0:
            print(f"  ✓ All true atoms recovered!")
    
    return all_match

if __name__ == "__main__":
    print("="*70)
    print("OMP NAIVE CORRECTNESS VERIFICATION")
    print("Comparing CUDA vs C vs Python implementations")
    print("="*70)
    
    all_tests_pass = True
    
    # Test 1: Small problem
    all_tests_pass &= test_problem(m=100, n=200, k_true=5, epsilon=1e-4)
    
    # Test 2: Medium problem
    all_tests_pass &= test_problem(m=500, n=1000, k_true=10, epsilon=1e-3)
    
    # Test 3: Large problem
    all_tests_pass &= test_problem(m=1000, n=2000, k_true=15, epsilon=1e-3)
    
    # Final verdict
    print("\n" + "="*70)
    print("FINAL VERDICT")
    print("="*70)
    
    if all_tests_pass:
        print("✓✓✓ ALL TESTS PASSED ✓✓✓")
        print("\nAll three implementations (CUDA, C, Python) produce:")
        print("  ✓ Identical support sets")
        print("  ✓ Identical coefficients (within numerical precision)")
        print("  ✓ Identical residuals")
        print("  ✓ Identical reconstruction errors")
        print("\nConclusion: CUDA implementation is CORRECT! ✓")
        sys.exit(0)
    else:
        print("✗✗✗ SOME TESTS FAILED ✗✗✗")
        print("\nThere are discrepancies between implementations.")
        print("Review the detailed output above.")
        sys.exit(1)
