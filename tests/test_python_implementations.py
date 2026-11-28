"""Correctness checks for the NumPy reference implementations.

Every SMV variant (QR, Cholesky, matrix inversion lemma) must select the same atoms and
return the same coefficients as the naive least-squares OMP, and every incremental-QR MMV
variant must match its non-QR counterpart.
"""

import numpy as np
import pytest

from conftest import make_problem
from OMP_python_implementation import (
    OMMP,
    OMMP_QR,
    OMMPMMV,
    OMMPMMV_QR,
    OMP_MIL,
    OMPMMV,
    OMPMMV_QR,
    OMP_Cholesky,
    OMP_QR,
    naive_OMP,
)

EPS = 1e-6
SEEDS = range(25)

SMV_VARIANTS = {
    "OMP_QR_1": OMP_QR.OMP_QR_1,
    "OMP_QR_2": OMP_QR.OMP_QR_2,
    "OMP_CHOL_1": OMP_Cholesky.OMP_CHOL_1,
    "OMP_CHOL_2": OMP_Cholesky.OMP_CHOL_2,
    "OMP_MIL": OMP_MIL.OMP_MIL,
}

MMV_PAIRS = {
    "OMMP": (OMMP.OMMP, OMMP_QR.OMMP, {}),
    "OMPMMV": (OMPMMV.OMPMMV, OMPMMV_QR.OMPMMV, {}),
    "OMMPMMV": (OMMPMMV.OMMPMMV, OMMPMMV_QR.OMMPMMV, {"submatrix_number": 4}),
}


def _close(x, ref, rtol=1e-8):
    return np.linalg.norm(np.ravel(x) - np.ravel(ref)) <= rtol * max(1.0, np.linalg.norm(ref))


@pytest.mark.parametrize("seed", SEEDS)
def test_naive_omp_recovers_easy_support(seed):
    A, B, X, support = make_problem(seed, k=6)
    omp = naive_OMP.OMP(A, B, eps_0=EPS, support_size=6)
    x = omp.Run()
    assert sorted(omp.Get_Support()) == list(support)
    assert _close(x, X[:, 0])


@pytest.mark.parametrize("name", SMV_VARIANTS)
@pytest.mark.parametrize("seed", SEEDS)
def test_smv_variant_matches_naive_omp(name, seed):
    # Non-unit-norm atoms on purpose: normalisation bugs only show up there.
    k = 1 + seed % 15
    A, B, _, _ = make_problem(seed, k=k, scale_atoms=True)
    ref = naive_OMP.OMP(A, B, eps_0=EPS, support_size=k)
    x_ref = ref.Run()

    variant = SMV_VARIANTS[name](A, B, eps_0=EPS, support_size=k)
    x = variant.Run()

    assert sorted(variant.Get_Support()) == sorted(ref.Get_Support())
    assert _close(x, x_ref)


def test_omp_qr_functional_wrapper():
    A, B, X, support = make_problem(0, k=8)
    x_s, selected, k, residual_energy = OMP_QR.omp_qr_python(A, B[:, 0], epsilon=EPS, max_iterations=8)
    assert k == 8
    assert sorted(selected) == list(support)
    assert residual_energy < 1e-12


@pytest.mark.parametrize("name", MMV_PAIRS)
@pytest.mark.parametrize("seed", SEEDS)
def test_mmv_qr_variant_matches_least_squares_version(name, seed):
    plain_cls, qr_cls, kwargs = MMV_PAIRS[name]
    k = 1 + seed % 12
    A, B, _, _ = make_problem(seed, k=k, num_vectors=8)

    plain = plain_cls(A, B, eps_0=EPS, support_size=k, **kwargs)
    X_plain = plain.Run()
    qr = qr_cls(A, B, eps_0=EPS, support_size=k, **kwargs)
    X_qr = qr.Run()

    assert sorted(qr.Get_Support()) == sorted(plain.Get_Support())
    assert _close(X_qr, X_plain, rtol=1e-7)


@pytest.mark.parametrize("name", ["OMPMMV", "OMMPMMV"])
@pytest.mark.parametrize("seed", SEEDS)
def test_joint_solvers_recover_support(name, seed):
    _, qr_cls, kwargs = MMV_PAIRS[name]
    A, B, X, support = make_problem(seed, k=10, num_vectors=8)
    solver = qr_cls(A, B, eps_0=EPS, support_size=10, **kwargs)
    X_hat = solver.Run()
    selected = set(solver.Get_Support())
    if name == "OMPMMV":
        assert selected == set(support)
    else:
        # Multi-atom selection can add an extra atom in the last batch; it must get a zero
        # coefficient, so the true support is included and the solution is still exact.
        assert set(support) <= selected
    assert _close(X_hat, X, rtol=1e-7)
