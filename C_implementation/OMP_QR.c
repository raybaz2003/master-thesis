#include <stdio.h>
#include <stdlib.h>
#include <cblas.h>
#include <lapacke.h>
#include <string.h>
#include <omp.h>
#include <math.h>

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_energy;
} OMP_Result;


void omp_sweep_function(double* Correlation, double* A, double* norms_A, double* Aq, double* b, double* Q, int k, int m, int n) {
    // A is m x n in column-major. Correlation = A^T * r
    // lda must be m for column-major storage
    if (k == 0) {
        // If first iteration, r = b, so Correlation = A^T * b
        cblas_dgemv(CblasColMajor, CblasTrans, m, n, 1.0, A, m, b, 1, 0.0, Correlation, 1);
        // Normalize by norms_A
        #pragma omp parallel for
        for (int j = 0; j < n; j++) {
            if (norms_A[j] != 0.0) {
                Correlation[j] /= norms_A[j];
            }
        }
    } else {
        // Use the last computed orthonormal vector (index k-1)
        double* q = Q + (k - 1) * m; // last column of Q
        // dot product of q and b
        double uq = cblas_ddot(m, q, 1, b, 1);
        // matrix vector product of A^T and q
        cblas_dgemv(CblasColMajor, CblasTrans, m, n, 1.0, A, m, q, 1, 0.0, Aq, 1);
        // scale Aq by uq
        if (uq != 1.0) cblas_dscal(n, uq, Aq, 1);
        // normalize Aq = Aq / norms_A
        #pragma omp parallel for
        for (int j = 0; j < n; j++) {
            if (norms_A[j] != 0.0) {
                Aq[j] /= norms_A[j];
            }
        }
        // Correlation = Correlation - Aq
        cblas_daxpy(n, -1.0, Aq, 1, Correlation, 1);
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

void omp_update_Q_R_function(double* A_S, double* Q, double* R, double* w, double* v, int m, int k, int max_iterations) {
    // allocate copies on the heap instead of VLAs to avoid stack overflow / corruption
    if (k == 0) {
        // Normalise first column and make it first column of Q
        memcpy(Q, A_S, m * sizeof(double));
        double norm_col = cblas_dnrm2(m, Q, 1);
        if (norm_col != 0.0) {
            cblas_dscal(m, 1.0 / norm_col, Q, 1);
        }
        // Set R(0,0)
        R[0] = norm_col;
    } else {
        //TODO: Allocate w and v once in the main
        //TODO: Create another R and alternate between them to avoid shifting
        double* phi = A_S + k * m; // k-th column of A_S
        // Compute w = Q^T * phi
        cblas_dgemv(CblasColMajor, CblasTrans, m, k, 1.0, Q, m, phi, 1, 0.0, w, 1);
        // Compute v = phi - Q * w
        memcpy(v, phi, m * sizeof(double));
        cblas_dgemv(CblasColMajor, CblasNoTrans, m, k, -1.0, Q, m, w, 1, 1.0, v, 1);
        // Compute norm of v (this is the correct new R(k,k))
        double norm = cblas_dnrm2(m, v, 1);
        // normalize v to get k-th column of Q
        if (norm != 0.0) {
            cblas_dscal(m, 1.0 / norm, v, 1);
        }
        // Set k-th column of Q
        memcpy(Q + k * m, v, m * sizeof(double));
        //Set k-th column of R
        memcpy(R + max_iterations * k, w, k * sizeof(double));
        R[k * max_iterations + k] = norm;
    }
}

void omp_update_residual_energy_function(double* Q, double* b, int m, int k, double* r_energy) {
    // Use the last orthonormal column q (k-1) to update residual energy:
    double* q = Q + k * m; // last column of Q
    double qTb = cblas_ddot(m, q, 1, b, 1);
    *r_energy -= qTb * qTb;
}

void omp_solve_R_function(double* R, double* A_S, double* b, int m, int k, int max_iterations, double* x_s) {
    // Store A_S^T * b in x_s
    cblas_dgemv(CblasColMajor, CblasTrans, m, k, 1.0, A_S, m, b, 1, 0.0, x_s, 1);
    // Solve R^T * y = A_S^T * b and store result in x_s
    cblas_dtrsv(CblasColMajor, CblasUpper, CblasTrans, CblasNonUnit, k, R, max_iterations, x_s, 1);
    // solve R * x_s = y and store result in x_s
    cblas_dtrsv(CblasColMajor, CblasUpper, CblasNoTrans, CblasNonUnit, k, R, max_iterations, x_s, 1);
}

OMP_Result* omp_qr_function(double* A, double* b, int m, int n, double epsilon, int max_iterations) {
    // Initialize
    int iteration = 0;
    double* norms_A = (double*) malloc(n * sizeof(double));
    #pragma omp parallel for
    for (int j = 0; j < n; j++) {
        norms_A[j] = cblas_dnrm2(m, A + j * m, 1);
    }
    double* Aq = (double*) malloc(n * sizeof(double));
    double* Q = (double*) malloc(m * max_iterations * sizeof(double)); // Q reserved for max_iterations columns
    double* R = (double*) malloc(max_iterations * max_iterations * sizeof(double)); // R is max_iterations x max_iterations
    double* w = (double*) malloc(max_iterations * sizeof(double)); // workspace for QR update
    double* v = (double*) malloc(m * sizeof(double)); // workspace for QR update
    double residual_energy_squared = cblas_dnrm2(m, b, 1);
    residual_energy_squared *= residual_energy_squared;
    double* Correlation = (double*) malloc(n * sizeof(double));
    double* A_S = (double*) malloc(m * max_iterations * sizeof(double)); // A_S reserved for max_iterations columns
    int* support = (int*) malloc(max_iterations * sizeof(int));

    while (iteration < max_iterations && residual_energy_squared > epsilon * epsilon) {
        omp_sweep_function(Correlation, A, norms_A, Aq, b, Q, iteration, m, n);
        omp_update_support_function(Correlation, n, &support[iteration]);
        omp_update_A_S_function(A, m, support, iteration, A_S);                 // adds column at index 'iteration'
        omp_update_Q_R_function(A_S, Q, R,  w, v, m, iteration, max_iterations);
        omp_update_residual_energy_function(Q, b, m, iteration, &residual_energy_squared);
        iteration++;
    }
    // Solve for x_s
    double* x_s = (double*) malloc(iteration * sizeof(double));
    omp_solve_R_function(R, A_S, b, m, iteration, max_iterations, x_s);

    // Build result: allocate and copy
    OMP_Result* result = (OMP_Result*) malloc(sizeof(OMP_Result));
    result->k = iteration;
    result->x_s = (double*) malloc((size_t)iteration * sizeof(double));
    result->support = (int*) malloc((size_t)iteration * sizeof(int));
    if (iteration > 0) {
        memcpy(result->x_s, x_s, iteration * sizeof(double));
        memcpy(result->support, support, iteration * sizeof(int));
    }
    result->residual_energy = residual_energy_squared;

    // free workspace and temporaries
    free(Correlation);
    free(x_s);
    free(A_S);
    free(support);
    free(norms_A);
    free(Q);
    free(R);
    free(w);
    free(v);

    return result;
}