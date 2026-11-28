"""Shared helpers for the test suite.

Run from the repository root:

    python -m pytest            # Python reference implementations only
    make cpu && python -m pytest  # also checks the C shared libraries in ./build
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

BUILD_DIR = os.environ.get("OMP_BUILD_DIR", os.path.join(ROOT, "build"))


def make_problem(seed, m=64, n=256, k=6, num_vectors=1, unit_norm=False, scale_atoms=False):
    """Noiseless joint-sparse problem B = A @ X with a random support of size k.

    Returns (A, B, X, support) with A and B in Fortran (column-major) order, which is
    what the C/CUDA libraries expect.
    """
    rng = np.random.default_rng(seed)
    A = rng.standard_normal((m, n))
    if unit_norm:
        A /= np.linalg.norm(A, axis=0)
    if scale_atoms:
        A *= rng.uniform(0.2, 3.0, size=n)
    support = np.sort(rng.choice(n, size=k, replace=False))
    X = np.zeros((n, num_vectors))
    X[support] = rng.standard_normal((k, num_vectors))
    B = A @ X
    return np.asfortranarray(A), np.asfortranarray(B), X, support
