# Tests Directory

This directory contains test and verification scripts for the OMP implementations.

## Files

### OMP QR Tests

#### `test_cuda_qr.py`
Quick validation test for the CUDA OMP QR implementation.
- Tests basic functionality with small problem  
- Verifies support recovery and reconstruction accuracy
- **Usage**: `python3 test_cuda_qr.py`
- **Expected**: All checks pass with ✓

#### `verify_cuda_correctness.py`
Comprehensive correctness verification for **OMP QR** comparing CUDA, C, and Python implementations.
- Tests multiple problem sizes (100×200, 500×1000, 1000×2000)
- Compares support sets, coefficients, and residuals
- Validates numerical precision (differences < 10⁻¹⁴)
- **Usage**: `python3 verify_cuda_correctness.py`
- **Expected**: "✓✓✓ ALL TESTS PASSED ✓✓✓"

### OMP Naive Tests

#### `verify_naive_cuda_correctness.py`
Comprehensive correctness verification for **OMP Naive** comparing CUDA, C, and Python implementations.
- Tests multiple problem sizes (100×200, 500×1000, 1000×2000)
- Compares support sets, coefficients, and residuals
- Validates numerical precision (differences < 10⁻¹⁴)
- Verifies all implementations produce identical results
- **Usage**: `python3 verify_naive_cuda_correctness.py`
- **Expected**: "✓✓✓ ALL TESTS PASSED ✓✓✓"

## Running Tests

From project root:
```bash
# Quick test (QR variant)
python3 tests/test_cuda_qr.py

# Full verification (QR variant)
python3 tests/verify_cuda_correctness.py

# Full verification (Naive variant)
python3 tests/verify_naive_cuda_correctness.py

# Run all tests
python3 tests/test_cuda_qr.py && \
python3 tests/verify_cuda_correctness.py && \
python3 tests/verify_naive_cuda_correctness.py
```

## Test Results

All tests verify that CUDA, C, and Python implementations produce:
- ✓ Identical support sets  
- ✓ Identical coefficients (within machine precision)
- ✓ Identical residuals
- ✓ 100% support recovery on test problems

### Latest Test Status

| Test | Status | Last Run |
|------|--------|----------|
| `test_cuda_qr.py` | ✓ PASS | March 2026 |
| `verify_cuda_correctness.py` (QR) | ✓ PASS | March 2026 |
| `verify_naive_cuda_correctness.py` (Naive) | ✓ PASS | March 2026 |

## Performance Notes

- **Naive tests** take ~10-30 seconds
- **QR tests** take ~10-30 seconds  
- Tests include problems up to 1000×2000
