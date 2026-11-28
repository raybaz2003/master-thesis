#include "omp_mmv_common.h"

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_norm;
} OMMP_Result;

static int select_ommp_batch(const double* C, int n, int num_vectors, const int* mask,
                             int* selected, int max_new) {
    int count = 0;
    for (int col = 0; col < num_vectors && count < max_new; ++col) {
        int best = -1;
        double best_score = 0.0;
        for (int atom = 0; atom < n; ++atom) {
            if (mask[atom]) continue;
            double score = fabs(C[atom + (size_t)col * n]);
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

OMMP_Result* ommp_function(double* A, double* B, int m, int n, int num_vectors,
                           double epsilon, int max_iterations) {
    int support_len = 0;
    double* norms_A = mmv_xcalloc((size_t)n);
    double* residuals = mmv_xcalloc((size_t)m * num_vectors);
    double* C = mmv_xcalloc((size_t)n * num_vectors);
    double* A_S = mmv_xcalloc((size_t)m * max_iterations);
    double* X_S = mmv_xcalloc((size_t)max_iterations * num_vectors);
    int* support = mmv_ixcalloc((size_t)max_iterations);
    int* mask = mmv_ixcalloc((size_t)n);
    int* selected = mmv_ixcalloc((size_t)num_vectors);

    mmv_compute_atom_norms(A, norms_A, m, n);
    memcpy(residuals, B, (size_t)m * num_vectors * sizeof(double));

    while (support_len < max_iterations && mmv_max_residual_norm(residuals, m, num_vectors) > epsilon) {
        mmv_compute_correlations(C, A, norms_A, residuals, m, n, num_vectors, 1);
        int remaining = max_iterations - support_len;
        int new_count = select_ommp_batch(C, n, num_vectors, mask, selected, remaining);
        if (new_count <= 0) break;
        for (int i = 0; i < new_count; ++i) {
            support[support_len++] = selected[i];
            mask[selected[i]] = 1;
        }
        mmv_build_A_S(A, m, support, support_len, A_S);
        if (mmv_solve_least_squares(A_S, B, m, support_len, num_vectors, X_S) != 0) break;
        mmv_update_residuals(A_S, X_S, B, m, support_len, num_vectors, residuals, epsilon);
    }

    OMMP_Result* result = (OMMP_Result*)malloc(sizeof(OMMP_Result));
    result->k = support_len;
    result->x_s = (double*)malloc((size_t)support_len * num_vectors * sizeof(double));
    result->support = (int*)malloc((size_t)support_len * sizeof(int));
    if (support_len > 0) {
        memcpy(result->x_s, X_S, (size_t)support_len * num_vectors * sizeof(double));
        memcpy(result->support, support, (size_t)support_len * sizeof(int));
    }
    result->residual_norm = mmv_max_residual_norm(residuals, m, num_vectors);

    free(norms_A); free(residuals); free(C); free(A_S); free(X_S); free(support); free(mask); free(selected);
    return result;
}
