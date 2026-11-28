#include <stdio.h>
#include <stdlib.h>
#include <cblas.h>
#include <lapacke.h>
#include <string.h>
#include <omp.h>

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_norm;
} OMP_Result;


void omp_sweep_function(double* Correlation, double* A, double* norms_A, double* r, int m, int n) {
    // A is m x n in column-major. Correlation = A^T * r
    // lda must be m for column-major storage
    cblas_dgemv(CblasColMajor, CblasTrans, m, n, 1.0, A, m, r, 1, 0.0, Correlation, 1);

    #pragma omp parallel for
    for (int j = 0; j < n; j++) {
        if (norms_A[j] != 0.0) {
            Correlation[j] /= norms_A[j];
        }
    }
}

void omp_update_support_function(double* Correlation, int n, int *support) {
    // cblas_idamax returns 0-based index for most CBLAS implementations
    *support = cblas_idamax(n, Correlation, 1);
}

void omp_update_A_S_function(double* A, int m, int* support, int iteration, double* A_S) {
    // Append the newly selected column (support[iteration]) as column 'iteration' of A_S.
    // A and A_S are column-major; copy whole column.
    int offset = iteration * m;
    int col = support[iteration];
    // copy column 'col' from A into column 'iteration' of A_S
    memcpy(A_S + offset, A + col * m, m * sizeof(double));
}

void omp_update_provisional_solution_function(double* A_S, double* b, int m, int k, double* x_s, double* work, lapack_int lwork) {
    // allocate copies on the heap instead of VLAs to avoid stack overflow / corruption
    double *A_S_copy = (double*) malloc((size_t)m * (size_t)k * sizeof(double));
    double *b_copy   = (double*) malloc((size_t)m * sizeof(double));

    memcpy(A_S_copy, A_S, (size_t)m * (size_t)k * sizeof(double));
    memcpy(b_copy, b, (size_t)m * sizeof(double));

    lapack_int info = LAPACKE_dgels_work(LAPACK_COL_MAJOR, 'N', (lapack_int)m, (lapack_int)k, 1, A_S_copy, (lapack_int)m, b_copy, (lapack_int)m, work, lwork);
    if (info == 0) {
        memcpy(x_s, b_copy, (size_t)k * sizeof(double)); // first k entries are the LS solution
    } else {
        fprintf(stderr, "LAPACKE_dgels failed with info = %d (m=%d, k=%d, lwork=%ld)\n", (int)info, m, k, (long)lwork);
    }

    free(A_S_copy);
    free(b_copy);
}

void omp_update_residual_function(double* A_S, double* x_s, double* b, int m, int k, double* r) {
    // r = b - A_S * x_s ; A_S is m x k (col-major) so lda = m
    memcpy(r, b, m * sizeof(double));
    cblas_dgemv(CblasColMajor, CblasNoTrans, m, k, -1.0, A_S, m, x_s, 1, 1.0, r, 1);
}

OMP_Result* omp_naive_function(double* A, double* b, int m, int n, double epsilon, int max_iterations) {
    // Initialize
    int iteration = 0;
    double* norms_A = (double*) malloc(n * sizeof(double));
    #pragma omp parallel for
    for (int j = 0; j < n; j++) {
        norms_A[j] = cblas_dnrm2(m, A + j * m, 1);
    }
    double* residual = (double*) malloc(m * sizeof(double));
    memcpy(residual, b, m * sizeof(double));
    double* Correlation = (double*) malloc(n * sizeof(double));
    double* x_s = (double*) malloc(max_iterations * sizeof(double));   // store provisional solutions up to max_iterations
    double* A_S = (double*) malloc(m * max_iterations * sizeof(double)); // A_S reserved for max_iterations columns
    int* support = (int*) malloc(max_iterations * sizeof(int));

    // Query optimal workspace for DGELS using max_iterations as number of columns
    lapack_int lwork = -1;
    double wkopt;
    LAPACKE_dgels_work(LAPACK_COL_MAJOR, 'N', m, max_iterations, 1, NULL, m, NULL, m, &wkopt, lwork);
    lwork = (lapack_int)wkopt;
    double* work = (double*) malloc((size_t)lwork * sizeof(double));

    while (iteration < max_iterations && cblas_dnrm2(m, residual, 1) > epsilon) {
        omp_sweep_function(Correlation, A, norms_A, residual, m, n);
        omp_update_support_function(Correlation, n, &support[iteration]);
        omp_update_A_S_function(A, m, support, iteration, A_S);                 // adds column at index 'iteration'
        omp_update_provisional_solution_function(A_S, b, m, iteration+1, x_s, work, lwork); // k = iteration+1
        omp_update_residual_function(A_S, x_s, b, m, iteration+1, residual);
        iteration++;
    }

    // Build result: allocate and copy
    OMP_Result* result = (OMP_Result*) malloc(sizeof(OMP_Result));
    result->k = iteration;
    result->x_s = (double*) malloc((size_t)iteration * sizeof(double));
    result->support = (int*) malloc((size_t)iteration * sizeof(int));
    if (iteration > 0) {
        memcpy(result->x_s, x_s, iteration * sizeof(double));
        memcpy(result->support, support, iteration * sizeof(int));
    }
    result->residual_norm = cblas_dnrm2(m, residual, 1);

    // free workspace and temporaries
    free(residual);
    free(Correlation);
    free(x_s);
    free(A_S);
    free(support);

    return result;
}