"""Checks the C (and, on a GPU machine, CUDA) shared libraries against the Python reference.

Each library is loaded with ctypes from ./build (override with OMP_BUILD_DIR). A test is
skipped when its library has not been built, so `python -m pytest` works on any machine:
`make cpu` enables the C checks, `make cuda` on a machine with an NVIDIA GPU enables the
CUDA checks.
"""

import ctypes as ct
import os
import shutil

import numpy as np
import pytest

from conftest import BUILD_DIR, make_problem
from OMP_python_implementation import OMMP_QR, OMMPMMV_QR, OMPMMV_QR, naive_OMP

EPS = 1e-6
SEEDS = range(10)
HAS_GPU = shutil.which("nvidia-smi") is not None


class Result(ct.Structure):
    # Every C/CUDA entry point returns a heap-allocated struct with this layout.
    _fields_ = [
        ("x_s", ct.POINTER(ct.c_double)),
        ("support", ct.POINTER(ct.c_int)),
        ("k", ct.c_int),
        ("residual", ct.c_double),
    ]


DP = ct.POINTER(ct.c_double)
_libc = ct.CDLL(None)
_libc.free.argtypes = [ct.c_void_p]
_libc.free.restype = None

# (library, function, kind) where kind is "smv", "mmv" or "mmv_sub" (extra submatrix_number arg)
CPU_LIBS = [
    ("libOMP_naive.so", "omp_naive_function", "smv"),
    ("libOMP_QR.so", "omp_qr_function", "smv"),
    ("libOMPMMV.so", "ompmmv_function", "mmv"),
    ("libOMPMMV_QR.so", "ompmmv_qr_function", "mmv"),
    ("libOMMP.so", "ommp_function", "mmv"),
    ("libOMMP_QR.so", "ommp_qr_function", "mmv"),
    ("libOMMPMMV.so", "ommpmmv_function", "mmv_sub"),
    ("libOMMPMMV_QR.so", "ommpmmv_qr_function", "mmv_sub"),
]
CUDA_LIBS = [
    ("libnaive_OMP_cuda.so", "omp_naive_function", "smv"),
    ("libOMP_QR_cuda.so", "omp_qr_function", "smv"),
    ("libOMPMMV_cuda.so", "ompmmv_cuda_function", "mmv"),
    ("libOMPMMV_QR_cuda.so", "ompmmv_qr_cuda_function", "mmv"),
    ("libOMMP_cuda.so", "ommp_cuda_function", "mmv"),
    ("libOMMP_QR_cuda.so", "ommp_qr_cuda_function", "mmv"),
    ("libOMMPMMV_cuda.so", "ommpmmv_cuda_function", "mmv_sub"),
    ("libOMMPMMV_QR_cuda.so", "ommpmmv_qr_cuda_function", "mmv_sub"),
]


def _load(library, function, kind):
    path = os.path.join(BUILD_DIR, library)
    if not os.path.exists(path):
        pytest.skip(f"{library} not built (run make)")
    func = getattr(ct.CDLL(path), function)
    func.restype = ct.POINTER(Result)
    if kind == "smv":
        func.argtypes = [DP, DP, ct.c_int, ct.c_int, ct.c_double, ct.c_int]
    elif kind == "mmv":
        func.argtypes = [DP, DP, ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_int]
    else:
        func.argtypes = [DP, DP, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_double, ct.c_int]
    return func


def _call(func, kind, A, B, max_iterations, submatrix_number=4):
    m, n = A.shape
    L = B.shape[1]
    a_ptr = A.ctypes.data_as(DP)
    if kind == "smv":
        b = np.ascontiguousarray(B[:, 0])
        res_ptr = func(a_ptr, b.ctypes.data_as(DP), m, n, EPS, max_iterations)
        L = 1
    elif kind == "mmv":
        res_ptr = func(a_ptr, B.ctypes.data_as(DP), m, n, L, EPS, max_iterations)
    else:
        res_ptr = func(a_ptr, B.ctypes.data_as(DP), m, n, L, submatrix_number, EPS, max_iterations)
    assert bool(res_ptr), "library returned NULL"

    res = res_ptr.contents
    k = int(res.k)
    support = np.ctypeslib.as_array(res.support, shape=(k,)).copy() if k else np.zeros(0, int)
    x_s = np.ctypeslib.as_array(res.x_s, shape=(k * L,)).copy() if k else np.zeros(0)
    for ptr in (res.x_s, res.support):
        if bool(ptr):
            _libc.free(ct.cast(ptr, ct.c_void_p))
    _libc.free(ct.cast(res_ptr, ct.c_void_p))

    X = np.zeros((n, L))
    X[support] = x_s.reshape((k, L), order="F")
    return sorted(int(i) for i in support), X


def _python_reference(function, A, B, k):
    if function.startswith("omp_"):
        ref = naive_OMP.OMP(A, B[:, :1], eps_0=EPS, support_size=k)
    elif function.startswith("ompmmv"):
        ref = OMPMMV_QR.OMPMMV(A, B, eps_0=EPS, support_size=k)
    elif function.startswith("ommpmmv"):
        ref = OMMPMMV_QR.OMMPMMV(A, B, eps_0=EPS, support_size=k, submatrix_number=4)
    else:
        ref = OMMP_QR.OMMP(A, B, eps_0=EPS, support_size=k)
    X = ref.Run()
    return sorted(ref.Get_Support()), np.asarray(X).reshape(A.shape[1], -1)


def _check(library, function, kind, seed):
    func = _load(library, function, kind)
    k = 2 + seed % 10
    A, B, _, _ = make_problem(seed, m=96, n=384, k=k, num_vectors=1 if kind == "smv" else 8)

    support, X = _call(func, kind, A, B, max_iterations=k)
    ref_support, X_ref = _python_reference(function, A, B, k)

    assert support == ref_support
    np.testing.assert_allclose(X, X_ref, rtol=1e-7, atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("library,function,kind", CPU_LIBS, ids=[lib for lib, _, _ in CPU_LIBS])
def test_cpu_library_matches_python(library, function, kind, seed):
    _check(library, function, kind, seed)


@pytest.mark.skipif(not HAS_GPU, reason="no NVIDIA GPU available")
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("library,function,kind", CUDA_LIBS, ids=[lib for lib, _, _ in CUDA_LIBS])
def test_cuda_library_matches_python(library, function, kind, seed):
    _check(library, function, kind, seed)
