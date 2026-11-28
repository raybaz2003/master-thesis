#include <stdio.h>
#include <stdlib.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <string.h>

typedef struct {
    double* x_s;
    int* support;
    int k;
    double residual_energy;
} OMP_Result;

__global__
void compute_column_norms_kernel(double* A_d, double* norms_d, int m, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col < n) {
        double sum = 0.0;
        for (int i = 0; i < m; i++) {
            double val = A_d[col * m + i];
            sum += val * val;
        }
        norms_d[col] = sqrt(sum);
    }
}

__global__
void normalize_by_norms_kernel(double* vec_d, double* norms_d, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        if (norms_d[idx] != 0.0) {
            vec_d[idx] /= norms_d[idx];
        }
    }
}

void omp_sweep_function(cublasHandle_t handle, double* Correlation_d, double* A_d, double* norms_A_d, 
                        double* Aq_d, double* b_d, double* Q_d, int k, int m, int n) {
    double alpha, beta;
    
    if (k == 0) {
        // First iteration: Correlation = A^T * b
        alpha = 1.0;
        beta = 0.0;
        cublasDgemv(handle, CUBLAS_OP_T, m, n, &alpha, A_d, m, b_d, 1, &beta, Correlation_d, 1);
        
        // Normalize by norms_A
        int blockSize = 256;
        int numBlocks = (n + blockSize - 1) / blockSize;
        normalize_by_norms_kernel<<<numBlocks, blockSize>>>(Correlation_d, norms_A_d, n);
        cudaDeviceSynchronize();
    } else {
        // Use the last computed orthonormal vector q (index k-1)
        double* q = Q_d + (k - 1) * m;
        
        // Compute uq = q^T * b (dot product)
        double uq;
        cublasDdot(handle, m, q, 1, b_d, 1, &uq);
        
        // Compute Aq = A^T * q
        alpha = 1.0;
        beta = 0.0;
        cublasDgemv(handle, CUBLAS_OP_T, m, n, &alpha, A_d, m, q, 1, &beta, Aq_d, 1);
        
        // Scale Aq by uq
        if (uq != 1.0) {
            cublasDscal(handle, n, &uq, Aq_d, 1);
        }
        
        // Normalize Aq by norms_A
        int blockSize = 256;
        int numBlocks = (n + blockSize - 1) / blockSize;
        normalize_by_norms_kernel<<<numBlocks, blockSize>>>(Aq_d, norms_A_d, n);
        cudaDeviceSynchronize();
        
        // Update Correlation: Correlation = Correlation - Aq
        alpha = -1.0;
        cublasDaxpy(handle, n, &alpha, Aq_d, 1, Correlation_d, 1);
    }
}

void omp_update_support_function(cublasHandle_t handle, double* Correlation_d, int n, int* support) {
    // Find max using cuBLAS (returns 1-based index)
    int max_index;
    cublasIdamax(handle, n, Correlation_d, 1, &max_index);
    *support = max_index - 1; // Convert to 0-based
}

void omp_update_A_S_function(double* A_d, int m, int* support, int iteration, double* A_S_d) {
    // Copy column support[iteration] from A to column 'iteration' of A_S
    int col = support[iteration];
    cudaMemcpy(A_S_d + iteration * m, A_d + col * m, m * sizeof(double), cudaMemcpyDeviceToDevice);
}

void omp_update_Q_R_function(cublasHandle_t handle, double* A_S_d, double* Q_d, double* R_d, 
                            double* w_d, double* v_d, int m, int k, int max_iterations) {
    double alpha, beta;
    
    if (k == 0) {
        // Normalize first column of A_S and make it first column of Q
        double* first_col = A_S_d;
        cudaMemcpy(Q_d, first_col, m * sizeof(double), cudaMemcpyDeviceToDevice);
        
        // Compute norm
        double norm_col;
        cublasDnrm2(handle, m, Q_d, 1, &norm_col);
        
        // Normalize Q column
        if (norm_col != 0.0) {
            double scale = 1.0 / norm_col;
            cublasDscal(handle, m, &scale, Q_d, 1);
        }
        
        // Set R(0,0)
        cudaMemcpy(R_d, &norm_col, sizeof(double), cudaMemcpyHostToDevice);
    } else {
        double* phi = A_S_d + k * m; // k-th column of A_S
        
        // Compute w = Q^T * phi (w is k x 1)
        alpha = 1.0;
        beta = 0.0;
        cublasDgemv(handle, CUBLAS_OP_T, m, k, &alpha, Q_d, m, phi, 1, &beta, w_d, 1);
        
        // Compute v = phi - Q * w
        cudaMemcpy(v_d, phi, m * sizeof(double), cudaMemcpyDeviceToDevice);
        alpha = -1.0;
        beta = 1.0;
        cublasDgemv(handle, CUBLAS_OP_N, m, k, &alpha, Q_d, m, w_d, 1, &beta, v_d, 1);
        
        // Compute norm of v
        double norm_v;
        cublasDnrm2(handle, m, v_d, 1, &norm_v);
        
        // Normalize v to get k-th column of Q
        if (norm_v != 0.0) {
            double scale = 1.0 / norm_v;
            cublasDscal(handle, m, &scale, v_d, 1);
        }
        
        // Copy v to k-th column of Q
        cudaMemcpy(Q_d + k * m, v_d, m * sizeof(double), cudaMemcpyDeviceToDevice);
        
        // Set k-th column of R: copy w to first k elements, then set R(k,k) = norm_v
        cudaMemcpy(R_d + max_iterations * k, w_d, k * sizeof(double), cudaMemcpyDeviceToDevice);
        cudaMemcpy(R_d + k * max_iterations + k, &norm_v, sizeof(double), cudaMemcpyHostToDevice);
    }
}

void omp_update_residual_energy_function(cublasHandle_t handle, double* Q_d, double* b_d, 
                                        int m, int k, double* r_energy) {
    // Use the last orthonormal column q (k-th) to update residual energy
    double* q = Q_d + k * m;
    double qTb;
    cublasDdot(handle, m, q, 1, b_d, 1, &qTb);
    *r_energy -= qTb * qTb;
}

void omp_solve_R_function(cublasHandle_t handle, double* R_d, double* A_S_d, double* b_d, 
                         int m, int k, int max_iterations, double* x_s_d) {
    double alpha = 1.0;
    double beta = 0.0;
    
    // Compute x_s = A_S^T * b
    cublasDgemv(handle, CUBLAS_OP_T, m, k, &alpha, A_S_d, m, b_d, 1, &beta, x_s_d, 1);
    
    // Solve R^T * y = A_S^T * b (R is upper triangular, stored column-major)
    cublasDtrsv(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_T, CUBLAS_DIAG_NON_UNIT, 
                k, R_d, max_iterations, x_s_d, 1);
    
    // Solve R * x_s = y
    cublasDtrsv(handle, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT, 
                k, R_d, max_iterations, x_s_d, 1);
}

extern "C"
OMP_Result* omp_qr_function(double* A_h, double* b_h, int m, int n, double epsilon, int max_iterations) {
    // Initialize cuBLAS handle
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) {
        fprintf(stderr, "cuBLAS initialization failed\n");
        return nullptr;
    }
    cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST);
    
    // Allocate device memory
    double *A_d, *b_d, *norms_A_d, *Correlation_d, *Aq_d;
    double *Q_d, *R_d, *w_d, *v_d, *A_S_d, *x_s_d;
    int* support_h = (int*) malloc(max_iterations * sizeof(int));
    
    if (!support_h) {
        cublasDestroy(handle);
        return nullptr;
    }
    
    cudaMalloc((void**)&A_d, m * n * sizeof(double));
    cudaMalloc((void**)&b_d, m * sizeof(double));
    cudaMalloc((void**)&norms_A_d, n * sizeof(double));
    cudaMalloc((void**)&Correlation_d, n * sizeof(double));
    cudaMalloc((void**)&Aq_d, n * sizeof(double));
    cudaMalloc((void**)&Q_d, m * max_iterations * sizeof(double));
    cudaMalloc((void**)&R_d, max_iterations * max_iterations * sizeof(double));
    cudaMalloc((void**)&w_d, max_iterations * sizeof(double));
    cudaMalloc((void**)&v_d, m * sizeof(double));
    cudaMalloc((void**)&A_S_d, m * max_iterations * sizeof(double));
    cudaMalloc((void**)&x_s_d, max_iterations * sizeof(double));
    
    // Copy input data to device
    cudaMemcpy(A_d, A_h, m * n * sizeof(double), cudaMemcpyHostToDevice);
    cudaMemcpy(b_d, b_h, m * sizeof(double), cudaMemcpyHostToDevice);
    
    // Precompute column norms of A
    int blockSize = 256;
    int numBlocks = (n + blockSize - 1) / blockSize;
    compute_column_norms_kernel<<<numBlocks, blockSize>>>(A_d, norms_A_d, m, n);
    cudaDeviceSynchronize();
    
    // Compute initial residual energy
    double residual_energy_squared;
    double b_norm;
    cublasDnrm2(handle, m, b_d, 1, &b_norm);
    residual_energy_squared = b_norm * b_norm;
    
    int iteration = 0;
    double epsilon_squared = epsilon * epsilon;
    
    // Main OMP loop
    while (iteration < max_iterations && residual_energy_squared > epsilon_squared) {
        omp_sweep_function(handle, Correlation_d, A_d, norms_A_d, Aq_d, b_d, Q_d, 
                          iteration, m, n);
        
        omp_update_support_function(handle, Correlation_d, n, &support_h[iteration]);
        
        omp_update_A_S_function(A_d, m, support_h, iteration, A_S_d);
        
        omp_update_Q_R_function(handle, A_S_d, Q_d, R_d, w_d, v_d, m, iteration, max_iterations);
        
        omp_update_residual_energy_function(handle, Q_d, b_d, m, iteration, &residual_energy_squared);
        
        iteration++;
    }
    
    // Solve for x_s
    omp_solve_R_function(handle, R_d, A_S_d, b_d, m, iteration, max_iterations, x_s_d);
    
    // Copy results to host
    double* x_s_h = (double*) malloc(iteration * sizeof(double));
    cudaMemcpy(x_s_h, x_s_d, iteration * sizeof(double), cudaMemcpyDeviceToHost);
    
    // Clean up
    cublasDestroy(handle);
    cudaFree(A_d);
    cudaFree(b_d);
    cudaFree(norms_A_d);
    cudaFree(Correlation_d);
    cudaFree(Aq_d);
    cudaFree(Q_d);
    cudaFree(R_d);
    cudaFree(w_d);
    cudaFree(v_d);
    cudaFree(A_S_d);
    cudaFree(x_s_d);
    
    // Build result
    OMP_Result* result = (OMP_Result*) malloc(sizeof(OMP_Result));
    result->x_s = x_s_h;
    result->support = (int*) malloc(iteration * sizeof(int));
    memcpy(result->support, support_h, iteration * sizeof(int));
    result->k = iteration;
    result->residual_energy = residual_energy_squared;
    
    free(support_h);
    return result;
}
