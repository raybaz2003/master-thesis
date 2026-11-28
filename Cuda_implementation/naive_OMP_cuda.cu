#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>
#include <cublas_v2.h>
#include <string.h>

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_norm;
} OMP_Result;

__global__
void take_column_norms(double* A_product_d, double* norms_d, int m, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) {
        norms_d[col] = sqrt(A_product_d[col + n * col]);
    }
}

__global__
void divide_by_norms(double* correlations, double* norms_d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        correlations[idx] /= norms_d[idx];
    }
}

void omp_sweep_function(cublasHandle_t handle, double* Correlation_d, double* A_d, double* residual_d, double* norms_d, int m, int n) {
    //matrix vector product using cblas (transpose of A times r)
    double alpha = 1.0;
    double beta = 0.0;
    cublasDgemv(handle, CUBLAS_OP_T, m, n, &alpha, A_d, m, residual_d, 1, &beta, Correlation_d, 1);
    //compute norms of each column of A
    divide_by_norms<<<(n + 255) / 256, 256>>>(Correlation_d, norms_d, n);
    cudaDeviceSynchronize();
}

void omp_update_support_function(cublasHandle_t handle, double* Correlation_d, int n, int *support) {
    // Find max using cuBLAS (operates on absolute values) - returns 1-based index
    int max_index;
    cublasIdamax(handle, n, Correlation_d, 1, &max_index);
    *support = max_index - 1; // Convert to 0-based
}

void omp_update_A_S_function(double* A_d, int m, int* support, int iteration, double* A_S_d) {
    // Copy column support[iteration] from A to column 'iteration' of A_S
    int col = support[iteration];
    cudaMemcpy(A_S_d + iteration * m, A_d + col * m, m * sizeof(double), cudaMemcpyDeviceToDevice);
}

void omp_update_provisional_solution_function(cusolverDnHandle_t solver_handle, cublasHandle_t cublas_handle, double* A_S_d, double* b_d, int m, int k, double* x_s_d) {
    // Solve least squares A_S * x = b using QR factorization (more stable than DDgels)
    // A_S_d: device m x k, b_d: device m x 1, x_s_d: device k x 1 (output)
    
    // Make copies since QR will overwrite
    double *d_A, *d_b;
    cudaMalloc((void**)&d_A, m * k * sizeof(double));
    cudaMalloc((void**)&d_b, m * sizeof(double));
    cudaMemcpy(d_A, A_S_d, m * k * sizeof(double), cudaMemcpyDeviceToDevice);
    cudaMemcpy(d_b, b_d, m * sizeof(double), cudaMemcpyDeviceToDevice);

    // Allocate tau for Householder reflectors
    int min_mn = (m < k) ? m : k;
    double* d_tau;
    cudaMalloc((void**)&d_tau, min_mn * sizeof(double));
    
    int* devInfo;
    cudaMalloc((void**)&devInfo, sizeof(int));
    
    // Query workspace for geqrf
    int lwork_geqrf = 0;
    cusolverDnDgeqrf_bufferSize(solver_handle, m, k, d_A, m, &lwork_geqrf);
    
    double* d_work;
    cudaMalloc((void**)&d_work, lwork_geqrf * sizeof(double));
    
    // QR factorization: A = Q * R (R stored in upper triangle of d_A, reflectors in lower)
    cusolverDnDgeqrf(solver_handle, m, k, d_A, m, d_tau, d_work, lwork_geqrf, devInfo);
    cudaDeviceSynchronize();
    
    // Apply Q^T to b: d_b := Q^T * d_b
    // Query workspace for ormqr
    int lwork_ormqr = 0;
    cusolverDnDormqr_bufferSize(solver_handle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, 1, k, d_A, m, d_tau, d_b, m, &lwork_ormqr);
    
    if (lwork_ormqr > lwork_geqrf) {
        cudaFree(d_work);
        cudaMalloc((void**)&d_work, lwork_ormqr * sizeof(double));
    }
    
    cusolverDnDormqr(solver_handle, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, 1, k, d_A, m, d_tau, d_b, m, d_work, lwork_ormqr, devInfo);
    cudaDeviceSynchronize();
    
    // Now d_b[0:k] = R * x, solve R * x = d_b[0:k] using triangular solve
    // Copy first k elements of d_b to x_s_d
    cudaMemcpy(x_s_d, d_b, k * sizeof(double), cudaMemcpyDeviceToDevice);
    
    // Solve R * x = y where R is upper triangular k x k in d_A
    cublasDtrsv(cublas_handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, k, d_A, m, x_s_d, 1);
    
    // Cleanup
    cudaFree(d_A);
    cudaFree(d_b);
    cudaFree(d_tau);
    cudaFree(d_work);
    cudaFree(devInfo);
}

void omp_update_residual_function(cublasHandle_t handle, double* A_S_d, double* x_s_d, double* b_d, int m, int k, double* r_d) {
    // r = b - A_S * x_s
    double alpha = -1.0;
    double beta = 1.0;
    cudaMemcpy(r_d, b_d, m * sizeof(double), cudaMemcpyDeviceToDevice);  // r = b
    cublasDgemv(handle, CUBLAS_OP_N, m, k, &alpha, A_S_d, m, x_s_d, 1, &beta, r_d, 1);  // r -= A_S * x_s
}

extern "C"
OMP_Result* omp_naive_function(double* A_h, double* b_h, int m, int n, double epsilon, int max_iterations) {
    // Initialize cuBLAS handle
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) return nullptr;
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    
    // Initialize cuSOLVER handle
    cusolverDnHandle_t solver_handle;
    if (cusolverDnCreate(&solver_handle) != CUSOLVER_STATUS_SUCCESS) {
        cublasDestroy(handle);
        return nullptr;
    }
    
    int iteration = 0;
    double *A_d, *b_d, *A_norms_d, *residual_d, *Correlation_d, *A_S_d, *x_s_d;
    int* support = (int*) malloc(max_iterations * sizeof(int));
    if (!support) return nullptr;
    
    // Allocate device memory
    cudaMalloc((void**)&A_d, m * n * sizeof(double));
    cudaMalloc((void**)&b_d, m * sizeof(double));
    cudaMalloc((void**)&residual_d, m * sizeof(double));
    cudaMalloc((void**)&A_norms_d, n * sizeof(double));
    cudaMalloc((void**)&Correlation_d, n * sizeof(double));
    cudaMalloc((void**)&A_S_d, m * max_iterations * sizeof(double));
    cudaMalloc((void**)&x_s_d, max_iterations * sizeof(double));
    
    cudaMemcpy(A_d, A_h, m * n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(b_d, b_h, m * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(residual_d, b_d, m * sizeof(double), cudaMemcpyDeviceToDevice);
    
    // Precompute norms of columns of A using A^T * A diagonal
    double* A_product_d;
    cudaMalloc((void**)&A_product_d, n * n * sizeof(double));
    double alpha = 1.0;
    double beta = 0.0;
    cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, n, n, m, &alpha, A_d, m, A_d, m, &beta, A_product_d, n);
    take_column_norms<<<(n + 255) / 256, 256>>>(A_product_d, A_norms_d, m, n);
    cudaDeviceSynchronize();
    cudaFree(A_product_d);
    
    // Compute initial residual norm
    double residual_norm_h;
    cublasDnrm2(handle, m, residual_d, 1, &residual_norm_h);

    while (iteration < max_iterations && residual_norm_h > epsilon) {
        omp_sweep_function(handle, Correlation_d, A_d, residual_d, A_norms_d, m, n);
        omp_update_support_function(handle, Correlation_d, n, &support[iteration]);
        omp_update_A_S_function(A_d, m, support, iteration, A_S_d);
        omp_update_provisional_solution_function(solver_handle, handle, A_S_d, b_d, m, iteration + 1, x_s_d);
        omp_update_residual_function(handle, A_S_d, x_s_d, b_d, m, iteration + 1, residual_d);
        cublasDnrm2(handle, m, residual_d, 1, &residual_norm_h);
        iteration++;
    }
    
    // Cleanup handles
    cusolverDnDestroy(solver_handle);
    cublasDestroy(handle);
    
    // Copy results to host
    double* x_s_h = (double*) malloc(iteration * sizeof(double));
    cudaMemcpy(x_s_h, x_s_d, iteration * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Free device memory
    cudaFree(A_d);
    cudaFree(b_d);
    cudaFree(residual_d);
    cudaFree(A_norms_d);
    cudaFree(Correlation_d);
    cudaFree(A_S_d);
    cudaFree(x_s_d);
    
    // Build result
    OMP_Result* result = (OMP_Result*) malloc(sizeof(OMP_Result));
    result->x_s = x_s_h;
    result->support = (int*) malloc(iteration * sizeof(int));
    memcpy(result->support, support, iteration * sizeof(int));
    result->k = iteration;
    result->residual_norm = residual_norm_h;
    
    free(support);
    return result;
}