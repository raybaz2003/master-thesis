#ifndef OMP_MMV_COMMON_H
#define OMP_MMV_COMMON_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cblas.h>
#include <lapacke.h>

static inline double* mmv_xcalloc(size_t count) {
    double* p = (double*)calloc(count, sizeof(double));
    if (!p) { fprintf(stderr, "double allocation failed\n"); exit(EXIT_FAILURE); }
    return p;
}

static inline int* mmv_ixcalloc(size_t count) {
    int* p = (int*)calloc(count, sizeof(int));
    if (!p) { fprintf(stderr, "int allocation failed\n"); exit(EXIT_FAILURE); }
    return p;
}

static inline void mmv_compute_atom_norms(const double* A, double* norms_A, int m, int n) {
    for (int j = 0; j < n; ++j) norms_A[j] = cblas_dnrm2(m, A + (size_t)j * m, 1);
}

static inline double mmv_max_residual_norm(const double* residuals, int m, int num_vectors) {
    double max_norm = 0.0;
    for (int j = 0; j < num_vectors; ++j) {
        double norm = cblas_dnrm2(m, residuals + (size_t)j * m, 1);
        if (norm > max_norm) max_norm = norm;
    }
    return max_norm;
}

static inline double mmv_max_sqrt_energy(const double* residual_energy, int num_vectors) {
    double max_e = 0.0;
    for (int j = 0; j < num_vectors; ++j) if (residual_energy[j] > max_e) max_e = residual_energy[j];
    return sqrt(max_e);
}

static inline void mmv_clean_solved_residuals(double* residuals, int m, int num_vectors, double epsilon) {
    for (int j = 0; j < num_vectors; ++j) {
        double norm = cblas_dnrm2(m, residuals + (size_t)j * m, 1);
        if (norm < epsilon) memset(residuals + (size_t)j * m, 0, (size_t)m * sizeof(double));
    }
}

static inline void mmv_compute_correlations(double* C, const double* A, const double* norms_A,
                                     const double* R, int m, int n, int num_vectors,
                                     int absolute_values) {
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                n, num_vectors, m,
                1.0, A, m, R, m, 0.0, C, n);
    for (int col = 0; col < num_vectors; ++col) {
        for (int atom = 0; atom < n; ++atom) {
            double v = C[atom + (size_t)col * n];
            if (norms_A[atom] != 0.0) v /= norms_A[atom];
            C[atom + (size_t)col * n] = absolute_values ? fabs(v) : v;
        }
    }
}

static inline void mmv_build_A_S(const double* A, int m, const int* support, int support_len, double* A_S) {
    for (int k = 0; k < support_len; ++k)
        memcpy(A_S + (size_t)k * m, A + (size_t)support[k] * m, (size_t)m * sizeof(double));
}

static inline int mmv_solve_least_squares(const double* A_S, const double* B,
                                   int m, int support_len, int num_vectors,
                                   double* X_S) {
    if (support_len <= 0) return 0;

    double* A_copy = (double*)malloc((size_t)m * support_len * sizeof(double));
    double* B_copy = (double*)malloc((size_t)m * num_vectors * sizeof(double));
    if (!A_copy || !B_copy) { free(A_copy); free(B_copy); return -1; }

    memcpy(A_copy, A_S, (size_t)m * support_len * sizeof(double));
    memcpy(B_copy, B, (size_t)m * num_vectors * sizeof(double));

    lapack_int info = LAPACKE_dgels(LAPACK_COL_MAJOR, 'N',
                                    (lapack_int)m, (lapack_int)support_len, (lapack_int)num_vectors,
                                    A_copy, (lapack_int)m,
                                    B_copy, (lapack_int)m);
    if (info == 0) {
        for (int col = 0; col < num_vectors; ++col) {
            for (int row = 0; row < support_len; ++row) {
                X_S[row + (size_t)col * support_len] = B_copy[row + (size_t)col * m];
            }
        }
    } else {
        fprintf(stderr, "LAPACKE_dgels failed with info=%d\n", (int)info);
    }

    free(A_copy);
    free(B_copy);
    return (int)info;
}

static inline void mmv_update_residuals(const double* A_S, const double* X_S, const double* B,
                                 int m, int support_len, int num_vectors,
                                 double* residuals, double epsilon) {
    memcpy(residuals, B, (size_t)m * num_vectors * sizeof(double));
    if (support_len > 0) {
        cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                    m, num_vectors, support_len,
                    -1.0, A_S, m, X_S, support_len,
                    1.0, residuals, m);
    }
    mmv_clean_solved_residuals(residuals, m, num_vectors, epsilon);
}

static inline int mmv_qr_add_atom(const double* A, int atom, int m, int max_support,
                           int* support, int* support_len, int* mask,
                           double* Q, double* R, double* w, double* v) {
    int k = *support_len;
    if (k >= max_support || atom < 0 || mask[atom]) return 0;

    const double* phi = A + (size_t)atom * m;
    double norm_phi = cblas_dnrm2(m, phi, 1);
    if (norm_phi <= 1e-14) return 0;

    if (k == 0) {
        memcpy(Q, phi, (size_t)m * sizeof(double));
        cblas_dscal(m, 1.0 / norm_phi, Q, 1);
        R[0] = norm_phi;
    } else {
        cblas_dgemv(CblasColMajor, CblasTrans, m, k,
                    1.0, Q, m, phi, 1, 0.0, w, 1);
        memcpy(v, phi, (size_t)m * sizeof(double));
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, k,
                    -1.0, Q, m, w, 1, 1.0, v, 1);
        double norm_v = cblas_dnrm2(m, v, 1);
        if (norm_v <= 1e-14) return 0;
        cblas_dscal(m, 1.0 / norm_v, v, 1);
        memcpy(Q + (size_t)k * m, v, (size_t)m * sizeof(double));
        for (int i = 0; i < k; ++i) R[i + (size_t)k * max_support] = w[i];
        R[k + (size_t)k * max_support] = norm_v;
    }

    support[k] = atom;
    mask[atom] = 1;
    *support_len = k + 1;
    return 1;
}

static inline void mmv_compute_residual_from_Q(const double* Q, int m, int support_len,
                                        const double* B, int num_vectors,
                                        double* residuals, double* QtB) {
    memcpy(residuals, B, (size_t)m * num_vectors * sizeof(double));
    if (support_len <= 0) return;
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                support_len, num_vectors, m,
                1.0, Q, m, B, m, 0.0, QtB, support_len);
    cblas_dgemm(CblasColMajor, CblasNoTrans, CblasNoTrans,
                m, num_vectors, support_len,
                -1.0, Q, m, QtB, support_len,
                1.0, residuals, m);
}

static inline void mmv_update_residual_energy_from_Q(const double* Q, int m, int support_len,
                                              const double* B, int num_vectors,
                                              double* residual_energy, double* QtB) {
    for (int col = 0; col < num_vectors; ++col) {
        double norm = cblas_dnrm2(m, B + (size_t)col * m, 1);
        residual_energy[col] = norm * norm;
    }
    if (support_len <= 0) return;

    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                support_len, num_vectors, m,
                1.0, Q, m, B, m, 0.0, QtB, support_len);

    for (int col = 0; col < num_vectors; ++col) {
        double e = residual_energy[col];
        for (int row = 0; row < support_len; ++row) {
            double t = QtB[row + (size_t)col * support_len];
            e -= t * t;
        }
        residual_energy[col] = e > 0.0 ? e : 0.0;
    }
}

static inline void mmv_qr_final_solve(const double* Q, const double* R, const double* B,
                               int m, int support_len, int max_support,
                               int num_vectors, double* X_S) {
    if (support_len <= 0) return;
    cblas_dgemm(CblasColMajor, CblasTrans, CblasNoTrans,
                support_len, num_vectors, m,
                1.0, Q, m, B, m, 0.0, X_S, support_len);
    cblas_dtrsm(CblasColMajor, CblasLeft, CblasUpper, CblasNoTrans, CblasNonUnit,
                support_len, num_vectors, 1.0, R, max_support, X_S, support_len);
}

#endif
