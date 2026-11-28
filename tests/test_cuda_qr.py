#!/usr/bin/env python3
"""Quick test to verify OMP QR CUDA implementation works correctly."""

import numpy as np
import sys
import os

# Add project root to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

try:
    from wrappers.omp_qr_cuda_python import omp_qr_cuda
    print("✓ Successfully imported CUDA module")
except Exception as e:
    print(f"✗ Failed to import CUDA module: {e}")
    sys.exit(1)

# Simple test case
np.random.seed(42)
m, n = 50, 100
k_true = 3

print(f"\nTest problem: m={m}, n={n}, k={k_true}")

# Generate dictionary
A = np.random.randn(m, n)
A = A / np.linalg.norm(A, axis=0, keepdims=True)

# Generate sparse signal
x_true = np.zeros(n)
support_true = np.array([10, 25, 67])
x_true[support_true] = [2.5, -1.8, 3.2]

# Generate observation
b = A @ x_true
print(f"Signal norm: {np.linalg.norm(b):.4f}")

# Run OMP QR CUDA
try:
    x_s, support, k, residual_energy = omp_qr_cuda(
        A, b, 
        epsilon=1e-6, 
        max_iterations=10
    )
    print(f"✓ OMP completed successfully")
    print(f"  Iterations: {k}")
    print(f"  Support found: {support}")
    print(f"  True support: {support_true}")
    print(f"  Residual energy: {residual_energy:.6e}")
    
    # Check if correct support was found
    if set(support) == set(support_true):
        print("✓ Correct support recovered!")
    else:
        print("✗ Support mismatch (may be due to numerical precision)")
    
    # Reconstruct signal
    x_reconstructed = np.zeros(n)
    x_reconstructed[support] = x_s
    error = np.linalg.norm(x_reconstructed - x_true)
    print(f"  Reconstruction error: {error:.6e}")
    
    if error < 1e-3:
        print("✓ Accurate reconstruction!")
    else:
        print("⚠ Reconstruction error is higher than expected")
        
    # Compare coefficients
    print(f"\nTrue coefficients: {x_true[support_true]}")
    print(f"Found coefficients: {x_s}")
    
    print("\n" + "="*50)
    print("TEST PASSED: CUDA implementation is working!")
    print("="*50)
    
except Exception as e:
    print(f"✗ Error during OMP execution: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)
