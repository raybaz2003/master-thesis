#!/usr/bin/env python3
"""
Correctness verification for CUDA MMV OMP implementations.
Compares CUDA implementations with Python reference implementations.
"""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from wrappers.ommp_cuda_python import ommp_cuda
from wrappers.ompmmv_cuda_python import ompmmv_cuda
from wrappers.ommpmmv_cuda_python import ommpmmv_cuda
from wrappers.ommp_qr_cuda_python import ommp_qr_cuda
from wrappers.ompmmv_qr_cuda_python import ompmmv_qr_cuda
from wrappers.ommpmmv_qr_cuda_python import ommpmmv_qr_cuda

from OMP_python_implementation.OMMP import OMMP
from OMP_python_implementation.OMPMMV import OMPMMV
from OMP_python_implementation.OMMPMMV import OMMPMMV
import OMP_python_implementation.OMMP_QR as OMMP_QR_module
import OMP_python_implementation.OMPMMV_QR as OMPMMV_QR_module
import OMP_python_implementation.OMMPMMV_QR as OMMPMMV_QR_module


def python_ommp(A, B, epsilon, support_size):
    """Wrapper for Python OMMP implementation."""
    alg = OMMP(A, B, epsilon, support_size)
    X = alg.Run()
    support = np.array(list(alg.S))
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def python_ompmmv(A, B, epsilon, support_size):
    """Wrapper for Python OMPMMV implementation."""
    alg = OMPMMV(A, B, epsilon, support_size)
    X = alg.Run()
    support = np.array(list(alg.S))
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def python_ommpmmv(A, B, epsilon, support_size, submatrix_number):
    """Wrapper for Python OMMPMMV implementation."""
    alg = OMMPMMV(A, B, epsilon, support_size, submatrix_number)
    X = alg.Run()
    support = np.array(list(alg.S))
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def python_ommp_qr(A, B, epsilon, support_size):
    """Wrapper for Python OMMP QR implementation."""
    alg = OMMP_QR_module.OMMP(A, B, epsilon, support_size)
    X = alg.Run()
    support = np.array(alg.S)
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def python_ompmmv_qr(A, B, epsilon, support_size):
    """Wrapper for Python OMPMMV QR implementation."""
    alg = OMPMMV_QR_module.OMPMMV(A, B, epsilon, support_size)
    X = alg.Run()
    support = np.array(alg.S)
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def python_ommpmmv_qr(A, B, epsilon, support_size, submatrix_number):
    """Wrapper for Python OMMPMMV QR implementation."""
    alg = OMMPMMV_QR_module.OMMPMMV(A, B, epsilon, support_size, submatrix_number)
    X = alg.Run()
    support = np.array(alg.S)
    k = len(support)
    iterations = alg.iterations
    
    # Extract solution
    A_s = A[:, support]
    X_S = X[support, :]
    residual = B - A_s @ X_S
    residual_norm = np.linalg.norm(residual)
    
    return X_S, support, k, iterations, residual_norm


def compare_results(alg_name, cuda_result, python_result, test_id):
    """Compare CUDA and Python results."""
    x_s_cuda, support_cuda, k_cuda, iterations_cuda, residual_cuda = cuda_result
    x_s_python, support_python, k_python, iterations_python, residual_python = python_result
    
    # Check k matches
    k_match = k_cuda == k_python
    
    # Check support sets match (order-agnostic)
    support_match = np.array_equal(np.sort(support_cuda), np.sort(support_python))
    
    # Check iterations match
    iterations_match = iterations_cuda == iterations_python
    
    # Check solution and residual are close (if support matches)
    if support_match:
        # Align solutions by sorting support
        sort_idx_cuda = np.argsort(support_cuda)
        sort_idx_python = np.argsort(support_python)
        x_s_cuda_sorted = x_s_cuda[sort_idx_cuda, :]
        x_s_python_sorted = x_s_python[sort_idx_python, :]
        
        solution_error = np.max(np.abs(x_s_cuda_sorted - x_s_python_sorted))
        residual_error = np.abs(residual_cuda - residual_python) / (np.abs(residual_python) + 1e-16)
    else:
        solution_error = np.inf
        residual_error = np.inf
    
    status = "✓" if (k_match and support_match and iterations_match) else "✗"
    
    print(f"{status} {alg_name} (Test {test_id})")
    print(f"    k:          CUDA={k_cuda}, Python={k_python}, Match={k_match}")
    print(f"    iterations: CUDA={iterations_cuda}, Python={iterations_python}, Match={iterations_match}")
    print(f"    support:    Match={support_match}")
    if support_match:
        print(f"    solution error:  {solution_error:.6e}")
        print(f"    residual error:  {residual_error:.6e}")
    
    return k_match and support_match and iterations_match


def run_test(test_id, m, n, L, k_max, epsilon, seed):
    """Run a single test case."""
    print(f"\n{'='*70}")
    print(f"Test {test_id}: m={m}, n={n}, L={L}, k_max={k_max}, epsilon={epsilon:.0e}, seed={seed}")
    print(f"{'='*70}")
    
    # Generate test problem
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    A = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-12)
    A = np.asfortranarray(A, dtype=np.float64)
    
    # Generate synthetic signals
    B_list = []
    for _ in range(L):
        k_true = rng.integers(2, min(5, k_max))
        support_true = rng.choice(n, k_true, replace=False)
        x_true = rng.standard_normal(k_true)
        b = A[:, support_true] @ x_true
        B_list.append(b)
    
    B = np.column_stack(B_list)
    B = np.asfortranarray(B, dtype=np.float64)
    
    results = {}
    all_pass = True
    
    # Test OMMP
    print("\nOMMP variants:")
    cuda_res = ommp_cuda(A, B, epsilon=epsilon, support_size=k_max)
    python_res = python_ommp(A, B, epsilon, k_max)
    if not compare_results("  OMMP", cuda_res, python_res, test_id):
        all_pass = False
    
    # Test OMPMMV
    cuda_res = ompmmv_cuda(A, B, epsilon=epsilon, support_size=k_max)
    python_res = python_ompmmv(A, B, epsilon, k_max)
    if not compare_results("  OMPMMV", cuda_res, python_res, test_id):
        all_pass = False
    
    # Test OMMPMMV
    submatrix_number = min(2, L)
    cuda_res = ommpmmv_cuda(A, B, epsilon=epsilon, support_size=k_max, submatrix_number=submatrix_number)
    python_res = python_ommpmmv(A, B, epsilon, k_max, submatrix_number)
    if not compare_results(f"  OMMPMMV (sub={submatrix_number})", cuda_res, python_res, test_id):
        all_pass = False
    
    # Test QR variants
    print("\nOMP QR variants:")
    cuda_res = ommp_qr_cuda(A, B, epsilon=epsilon, support_size=k_max)
    python_res = python_ommp_qr(A, B, epsilon, k_max)
    if not compare_results("  OMMP_QR", cuda_res, python_res, test_id):
        all_pass = False
    
    # Test OMPMMV_QR
    cuda_res = ompmmv_qr_cuda(A, B, epsilon=epsilon, support_size=k_max)
    python_res = python_ompmmv_qr(A, B, epsilon, k_max)
    if not compare_results("  OMPMMV_QR", cuda_res, python_res, test_id):
        all_pass = False
    
    # Test OMMPMMV_QR
    cuda_res = ommpmmv_qr_cuda(A, B, epsilon=epsilon, support_size=k_max, submatrix_number=submatrix_number)
    python_res = python_ommpmmv_qr(A, B, epsilon, k_max, submatrix_number)
    if not compare_results(f"  OMMPMMV_QR (sub={submatrix_number})", cuda_res, python_res, test_id):
        all_pass = False
    
    return all_pass


def main():
    """Run all correctness tests."""
    print("\n" + "="*70)
    print("CUDA MMV OMP Correctness Verification")
    print("="*70)
    
    # Test configurations
    test_configs = [
        # (test_id, m, n, L, k_max, epsilon, seed)
        (1, 64, 128, 4, 8, 1e-6, 0),
        (2, 100, 200, 6, 10, 1e-5, 1),
        (3, 128, 256, 8, 16, 1e-7, 2),
        (4, 50, 100, 3, 6, 1e-4, 3),
        (5, 256, 512, 10, 20, 1e-6, 4),
    ]
    
    results = []
    for test_id, m, n, L, k_max, epsilon, seed in test_configs:
        try:
            passed = run_test(test_id, m, n, L, k_max, epsilon, seed)
            results.append((test_id, passed))
        except Exception as e:
            print(f"\n✗ Test {test_id} FAILED with exception:")
            print(f"  {type(e).__name__}: {e}")
            results.append((test_id, False))
    
    # Summary
    print(f"\n{'='*70}")
    print("SUMMARY")
    print(f"{'='*70}")
    for test_id, passed in results:
        status = "✓ PASS" if passed else "✗ FAIL"
        print(f"{status}: Test {test_id}")
    
    total_pass = sum(1 for _, p in results if p)
    total_tests = len(results)
    print(f"\nTotal: {total_pass}/{total_tests} tests passed")
    
    if total_pass == total_tests:
        print("\n✓ All tests passed!")
        return 0
    else:
        print(f"\n✗ {total_tests - total_pass} test(s) failed")
        return 1


if __name__ == "__main__":
    sys.exit(main())
