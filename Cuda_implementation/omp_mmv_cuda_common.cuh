#ifndef OMP_MMV_CUDA_COMMON_CUH
#define OMP_MMV_CUDA_COMMON_CUH

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cusolverDn.h>

#define CUDA_CHECK(call) do { cudaError_t err__ = (call); if (err__ != cudaSuccess) { \
    fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err__)); goto cleanup; } } while (0)
#define CUBLAS_CHECK(call) do { cublasStatus_t st__ = (call); if (st__ != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr, "cuBLAS error %s:%d: %d\n", __FILE__, __LINE__, (int)st__); goto cleanup; } } while (0)
#define CUSOLVER_CHECK(call) do { cusolverStatus_t st__ = (call); if (st__ != CUSOLVER_STATUS_SUCCESS) { \
    fprintf(stderr, "cuSOLVER error %s:%d: %d\n", __FILE__, __LINE__, (int)st__); goto cleanup; } } while (0)

static inline int div_up_int(int a, int b) { return (a + b - 1) / b; }

__global__ void mmv_column_norms_kernel(const double* A, double* norms, int m, int n) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= n) return;
    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        double v = A[(size_t)col * m + i];
        sum += v * v;
    }
    norms[col] = sqrt(sum);
}

__global__ void mmv_normalize_abs_correlations_kernel(double* C, const double* norms, int n, int L, int absolute_values) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * L;
    if (idx >= total) return;
    int atom = (int)(idx % n);
    double v = C[idx];
    if (norms[atom] != 0.0) v /= norms[atom];
    C[idx] = absolute_values ? fabs(v) : v;
}

__global__ void mmv_zero_supported_rows_kernel(double* C, const int* support_mask, int n, int L) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n * L;
    if (idx >= total) return;
    int atom = (int)(idx % n);
    if (support_mask[atom]) C[idx] = 0.0;
}

__global__ void mmv_clean_residual_columns_kernel(double* R, int m, int L, double eps) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= L) return;
    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        double v = R[(size_t)col * m + i];
        sum += v * v;
    }
    if (sqrt(sum) < eps) {
        for (int i = 0; i < m; ++i) R[(size_t)col * m + i] = 0.0;
    }
}

__global__ void mmv_residual_energy_from_B_kernel(const double* B, double* energy, int m, int L) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= L) return;
    double sum = 0.0;
    for (int i = 0; i < m; ++i) {
        double v = B[(size_t)col * m + i];
        sum += v * v;
    }
    energy[col] = sum;
}

__global__ void mmv_residual_energy_from_QTB_kernel(const double* B_energy, const double* QTB, double* energy,
                                                    int k, int L) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= L) return;
    double e = B_energy[col];
    for (int i = 0; i < k; ++i) {
        double v = QTB[i + (size_t)col * k];
        e -= v * v;
    }
    energy[col] = (e > 0.0) ? e : 0.0;
}

__global__ void mmv_update_energy_last_q_kernel(double* energy, const double* qTB, int L) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    if (col >= L) return;
    double e = energy[col] - qTB[col] * qTB[col];
    energy[col] = e > 0.0 ? e : 0.0;
}

static inline double host_max_sqrt_energy(const double* energy, int L) {
    double maxe = 0.0;
    for (int i = 0; i < L; ++i) if (energy[i] > maxe) maxe = energy[i];
    return sqrt(maxe);
}

static inline double host_max_residual_norm(const double* R, int m, int L) {
    double maxn = 0.0;
    for (int c = 0; c < L; ++c) {
        double s = 0.0;
        for (int i = 0; i < m; ++i) {
            double v = R[(size_t)c * m + i];
            s += v * v;
        }
        double nrm = sqrt(s);
        if (nrm > maxn) maxn = nrm;
    }
    return maxn;
}

static inline int cuda_build_A_S(cublasHandle_t handle, const double* A_d, int m, const int* support_h, int k, double* A_S_d) {
    (void)handle;  // kept for a uniform helper signature
    for (int j = 0; j < k; ++j) {
        cudaError_t err = cudaMemcpy(A_S_d + (size_t)j * m, A_d + (size_t)support_h[j] * m,
                                     (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) return -1;
    }
    return 0;
}

static inline int cuda_solve_lstsq_multi_rhs(cusolverDnHandle_t solver, cublasHandle_t cublas,
                                      const double* A_S_d, const double* B_d,
                                      int m, int k, int L, double* X_S_d) {
    if (k <= 0) return 0;
    int info_h = 0;
    double *A_work = NULL, *B_work = NULL, *tau = NULL, *work = NULL;
    int *devInfo = NULL;
    int lwork_geqrf = 0, lwork_ormqr = 0, lwork = 0;

    if (cudaMalloc((void**)&A_work, (size_t)m * k * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&B_work, (size_t)m * L * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&tau, (size_t)k * sizeof(double)) != cudaSuccess) goto fail;
    if (cudaMalloc((void**)&devInfo, sizeof(int)) != cudaSuccess) goto fail;
    cudaMemcpy(A_work, A_S_d, (size_t)m * k * sizeof(double), cudaMemcpyDeviceToDevice);
    cudaMemcpy(B_work, B_d, (size_t)m * L * sizeof(double), cudaMemcpyDeviceToDevice);

    if (cusolverDnDgeqrf_bufferSize(solver, m, k, A_work, m, &lwork_geqrf) != CUSOLVER_STATUS_SUCCESS) goto fail;
    if (cusolverDnDormqr_bufferSize(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, L, k,
                                    A_work, m, tau, B_work, m, &lwork_ormqr) != CUSOLVER_STATUS_SUCCESS) goto fail;
    lwork = (lwork_geqrf > lwork_ormqr) ? lwork_geqrf : lwork_ormqr;
    if (cudaMalloc((void**)&work, (size_t)lwork * sizeof(double)) != cudaSuccess) goto fail;

    if (cusolverDnDgeqrf(solver, m, k, A_work, m, tau, work, lwork, devInfo) != CUSOLVER_STATUS_SUCCESS) goto fail;
    if (cusolverDnDormqr(solver, CUBLAS_SIDE_LEFT, CUBLAS_OP_T, m, L, k,
                         A_work, m, tau, B_work, m, work, lwork, devInfo) != CUSOLVER_STATUS_SUCCESS) goto fail;

    cudaMemcpy(&info_h, devInfo, sizeof(int), cudaMemcpyDeviceToHost);
    if (info_h != 0) goto fail;

    // X_S_d receives the first k rows of B_work. Since B_work has ld=m and X has ld=k, copy column by column.
    for (int col = 0; col < L; ++col) {
        cudaMemcpy(X_S_d + (size_t)col * k, B_work + (size_t)col * m,
                   (size_t)k * sizeof(double), cudaMemcpyDeviceToDevice);
        cublasDtrsv(cublas, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N, CUBLAS_DIAG_NON_UNIT,
                    k, A_work, m, X_S_d + (size_t)col * k, 1);
    }

    cudaFree(A_work); cudaFree(B_work); cudaFree(tau); cudaFree(work); cudaFree(devInfo);
    return 0;
fail:
    if (A_work) cudaFree(A_work); if (B_work) cudaFree(B_work); if (tau) cudaFree(tau);
    if (work) cudaFree(work); if (devInfo) cudaFree(devInfo);
    return -1;
}

static inline int cuda_qr_add_atom(cublasHandle_t handle, const double* A_d, int atom, int m, int max_k,
                            int* support_h, int* support_mask_h, int* support_len,
                            double* Q_d, double* R_d, double* w_d, double* v_d, int* support_mask_d) {
    int k = *support_len;
    if (k >= max_k || support_mask_h[atom]) return 0;
    const double* phi = A_d + (size_t)atom * m;
    double norm_phi = 0.0, norm_v = 0.0;
    if (k == 0) {
        cublasDnrm2(handle, m, phi, 1, &norm_phi);
        if (norm_phi <= 1e-14) return 0;
        cudaMemcpy(Q_d, phi, (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice);
        double inv = 1.0 / norm_phi;
        cublasDscal(handle, m, &inv, Q_d, 1);
        cudaMemcpy(R_d, &norm_phi, sizeof(double), cudaMemcpyHostToDevice);
    } else {
        const double alpha = 1.0, beta0 = 0.0, beta1 = 1.0, minus = -1.0;
        cublasDgemv(handle, CUBLAS_OP_T, m, k, &alpha, Q_d, m, phi, 1, &beta0, w_d, 1);
        cudaMemcpy(v_d, phi, (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice);
        cublasDgemv(handle, CUBLAS_OP_N, m, k, &minus, Q_d, m, w_d, 1, &beta1, v_d, 1);
        cublasDnrm2(handle, m, v_d, 1, &norm_v);
        if (norm_v <= 1e-14) return 0;
        double inv = 1.0 / norm_v;
        cublasDscal(handle, m, &inv, v_d, 1);
        cudaMemcpy(Q_d + (size_t)k * m, v_d, (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice);
        cudaMemcpy(R_d + (size_t)k * max_k, w_d, (size_t)k * sizeof(double), cudaMemcpyDeviceToDevice);
        cudaMemcpy(R_d + k + (size_t)k * max_k, &norm_v, sizeof(double), cudaMemcpyHostToDevice);
    }
    support_h[k] = atom;
    support_mask_h[atom] = 1;
    int one = 1;
    cudaMemcpy(support_mask_d + atom, &one, sizeof(int), cudaMemcpyHostToDevice);
    *support_len = k + 1;
    return 1;
}

static inline int cuda_qr_final_solve(cublasHandle_t handle, double* Q_d, double* R_d, const double* B_d,
                               int m, int k, int max_k, int L, double* X_S_d) {
    if (k <= 0) return 0;
    const double alpha = 1.0, beta = 0.0;
    cublasStatus_t st = cublasDgemm(handle, CUBLAS_OP_T, CUBLAS_OP_N, k, L, m,
                                    &alpha, Q_d, m, B_d, m, &beta, X_S_d, k);
    if (st != CUBLAS_STATUS_SUCCESS) return -1;
    // R is stored with leading dimension max_k; X has leading dimension k.
    st = cublasDtrsm(handle, CUBLAS_SIDE_LEFT, CUBLAS_FILL_MODE_UPPER, CUBLAS_OP_N,
                     CUBLAS_DIAG_NON_UNIT, k, L, &alpha, R_d, max_k, X_S_d, k);
    return st == CUBLAS_STATUS_SUCCESS ? 0 : -1;
}

#endif
