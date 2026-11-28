#include "omp_mmv_common.h"

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_energy;
} OMMPMMV_QR_Result;

static int select_ommpmmv_batch(const double* C, int n, int num_vectors, int submatrix_number,
                                const int* mask, int* selected, int max_new) {
    if (submatrix_number < 1) submatrix_number = 1;
    if (submatrix_number > num_vectors) submatrix_number = num_vectors;
    int sub_size = num_vectors / submatrix_number;
    int count = 0;

    for (int block = 0; block < submatrix_number && count < max_new; ++block) {
        int start = block * sub_size;
        int end = (block == submatrix_number - 1) ? num_vectors : (block + 1) * sub_size;
        int best = -1;
        double best_score = 0.0;

        for (int atom = 0; atom < n; ++atom) {
            if (mask[atom]) continue;
            double score = 0.0;
            for (int col = start; col < end; ++col) score += fabs(C[atom + (size_t)col * n]);
            if (best < 0 || score > best_score) { best = atom; best_score = score; }
        }

        if (best >= 0 && best_score > 0.0) {
            int duplicate = 0;
            for (int i = 0; i < count; ++i) if (selected[i] == best) { duplicate = 1; break; }
            if (!duplicate) selected[count++] = best;
        }
    }
    return count;
}

OMMPMMV_QR_Result* ommpmmv_qr_function(double* A, double* B, int m, int n, int num_vectors,
                                       int submatrix_number, double epsilon, int max_iterations) {
    int support_len = 0;
    double* norms_A = mmv_xcalloc((size_t)n);
    double* residuals = mmv_xcalloc((size_t)m * num_vectors);
    double* C = mmv_xcalloc((size_t)n * num_vectors);
    double* Q = mmv_xcalloc((size_t)m * max_iterations);
    double* R = mmv_xcalloc((size_t)max_iterations * max_iterations);
    double* X_S = mmv_xcalloc((size_t)max_iterations * num_vectors);
    double* QtB = mmv_xcalloc((size_t)max_iterations * num_vectors);
    double* residual_energy = mmv_xcalloc((size_t)num_vectors);
    double* w = mmv_xcalloc((size_t)max_iterations);
    double* v = mmv_xcalloc((size_t)m);
    int* support = mmv_ixcalloc((size_t)max_iterations);
    int* mask = mmv_ixcalloc((size_t)n);
    int* selected = mmv_ixcalloc((size_t)(submatrix_number > 1 ? submatrix_number : 1));

    mmv_compute_atom_norms(A, norms_A, m, n);
    mmv_update_residual_energy_from_Q(Q, m, 0, B, num_vectors, residual_energy, QtB);

    while (support_len < max_iterations && mmv_max_sqrt_energy(residual_energy, num_vectors) > epsilon) {
        mmv_compute_residual_from_Q(Q, m, support_len, B, num_vectors, residuals, QtB);
        mmv_clean_solved_residuals(residuals, m, num_vectors, epsilon);
        mmv_compute_correlations(C, A, norms_A, residuals, m, n, num_vectors, 0);
        int remaining = max_iterations - support_len;
        int new_count = select_ommpmmv_batch(C, n, num_vectors, submatrix_number, mask, selected, remaining);
        if (new_count <= 0) break;
        for (int i = 0; i < new_count; ++i)
            mmv_qr_add_atom(A, selected[i], m, max_iterations, support, &support_len, mask, Q, R, w, v);
        mmv_update_residual_energy_from_Q(Q, m, support_len, B, num_vectors, residual_energy, QtB);
    }

    if (support_len > 0) mmv_qr_final_solve(Q, R, B, m, support_len, max_iterations, num_vectors, X_S);

    OMMPMMV_QR_Result* result = (OMMPMMV_QR_Result*)malloc(sizeof(OMMPMMV_QR_Result));
    result->k = support_len;
    result->x_s = (double*)malloc((size_t)support_len * num_vectors * sizeof(double));
    result->support = (int*)malloc((size_t)support_len * sizeof(int));
    if (support_len > 0) {
        memcpy(result->x_s, X_S, (size_t)support_len * num_vectors * sizeof(double));
        memcpy(result->support, support, (size_t)support_len * sizeof(int));
    }
    result->residual_energy = 0.0;
    for (int col = 0; col < num_vectors; ++col) if (residual_energy[col] > result->residual_energy) result->residual_energy = residual_energy[col];

    free(norms_A); free(residuals); free(C); free(Q); free(R); free(X_S); free(QtB); free(residual_energy); free(w); free(v); free(support); free(mask); free(selected);
    return result;
}
