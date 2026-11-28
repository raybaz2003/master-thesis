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

static double host_max_sqrt_energy(const double* energy, int L) {
    double maxe = 0.0;
    for (int i = 0; i < L; ++i) if (energy[i] > maxe) maxe = energy[i];
    return sqrt(maxe);
}

static double host_max_residual_norm(const double* R, int m, int L) {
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

static int cuda_build_A_S(cublasHandle_t handle, const double* A_d, int m, const int* support_h, int k, double* A_S_d) {
    for (int j = 0; j < k; ++j) {
        cudaError_t err = cudaMemcpy(A_S_d + (size_t)j * m, A_d + (size_t)support_h[j] * m,
                                     (size_t)m * sizeof(double), cudaMemcpyDeviceToDevice);
        if (err != cudaSuccess) return -1;
    }
    return 0;
}

static int cuda_solve_lstsq_multi_rhs(cusolverDnHandle_t solver, cublasHandle_t cublas,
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

static int cuda_qr_add_atom(cublasHandle_t handle, const double* A_d, int atom, int m, int max_k,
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

static int cuda_qr_final_solve(cublasHandle_t handle, double* Q_d, double* R_d, const double* B_d,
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



// Optimized sliding-window selection.
// Pass 1: one block scans one tile of atoms and computes partial argmax for ALL windows.
// This reuses overlapping correlation columns with an incremental sliding sum.
__global__ void mmv_sliding_l1_argmax_tile_kernel(
    const double* __restrict__ C,
    const int* __restrict__ support_mask,
    int n, int L, int window_size, int num_windows, int num_tiles,
    int* __restrict__ partial_atoms,
    double* __restrict__ partial_scores
) {
    int tile = blockIdx.x;
    int tid = threadIdx.x;
    int atom = tile * blockDim.x + tid;

    extern __shared__ unsigned char smem[];
    double* s_scores = (double*)smem;
    int* s_atoms = (int*)(s_scores + blockDim.x);

    int valid = (atom < n) && (!support_mask || !support_mask[atom]);

    double score = 0.0;
    if (valid) {
        // Initial window [0, window_size-1]. C is column-major: C[atom + col*n].
        for (int j = 0; j < window_size; ++j) {
            score += C[atom + (size_t)j * n];
        }
    }

    for (int win = 0; win < num_windows; ++win) {
        s_scores[tid] = valid ? score : -1.0;
        s_atoms[tid] = valid ? atom : -1;
        __syncthreads();

        // Block reduction: best atom inside this atom tile for this window.
        for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                double other_score = s_scores[tid + stride];
                int other_atom = s_atoms[tid + stride];
                double cur_score = s_scores[tid];
                int cur_atom = s_atoms[tid];
                if (other_atom >= 0 &&
                    (cur_atom < 0 || other_score > cur_score ||
                     (other_score == cur_score && other_atom < cur_atom))) {
                    s_scores[tid] = other_score;
                    s_atoms[tid] = other_atom;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            size_t out = (size_t)win * num_tiles + tile;
            partial_scores[out] = s_scores[0];
            partial_atoms[out] = s_atoms[0];
        }
        __syncthreads();

        // Slide to next window: add entering column, remove leaving column.
        if (valid && win + 1 < num_windows) {
            int leaving_col = win;
            int entering_col = win + window_size;
            score += C[atom + (size_t)entering_col * n]
                   - C[atom + (size_t)leaving_col * n];
        }
    }
}

// Pass 2: one block per window reduces the partial argmax values from all atom tiles.
__global__ void mmv_sliding_l1_argmax_finalize_kernel(
    const int* __restrict__ partial_atoms,
    const double* __restrict__ partial_scores,
    int num_windows, int num_tiles,
    int* __restrict__ selected_atoms,
    double* __restrict__ selected_scores
) {
    int win = blockIdx.x;
    int tid = threadIdx.x;
    if (win >= num_windows) return;

    extern __shared__ unsigned char smem[];
    double* s_scores = (double*)smem;
    int* s_atoms = (int*)(s_scores + blockDim.x);

    double best_score = -1.0;
    int best_atom = -1;

    for (int tile = tid; tile < num_tiles; tile += blockDim.x) {
        size_t idx = (size_t)win * num_tiles + tile;
        int atom = partial_atoms[idx];
        double score = partial_scores[idx];
        if (atom >= 0 &&
            (best_atom < 0 || score > best_score ||
             (score == best_score && atom < best_atom))) {
            best_score = score;
            best_atom = atom;
        }
    }

    s_scores[tid] = best_score;
    s_atoms[tid] = best_atom;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            double other_score = s_scores[tid + stride];
            int other_atom = s_atoms[tid + stride];
            double cur_score = s_scores[tid];
            int cur_atom = s_atoms[tid];
            if (other_atom >= 0 &&
                (cur_atom < 0 || other_score > cur_score ||
                 (other_score == cur_score && other_atom < cur_atom))) {
                s_scores[tid] = other_score;
                s_atoms[tid] = other_atom;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        selected_atoms[win] = s_atoms[0];
        selected_scores[win] = s_scores[0];
    }
}


typedef struct { double* x_s; int* support; int k; double residual_energy; } OMMPMMV_QR_CUDA_Result;

static int compact_selected_windows_host(const int* window_atoms, const double* window_scores,
                                         int num_windows, const int* support_mask,
                                         int* selected, int max_new) {
    int count = 0;
    for (int w = 0; w < num_windows && count < max_new; ++w) {
        int atom = window_atoms[w];
        double score = window_scores[w];
        if (atom < 0 || score <= 0.0) continue;
        if (support_mask && support_mask[atom]) continue;

        int duplicate = 0;
        for (int i = 0; i < count; ++i) {
            if (selected[i] == atom) { duplicate = 1; break; }
        }
        if (!duplicate) selected[count++] = atom;
    }
    return count;
}

extern "C"
OMMPMMV_QR_CUDA_Result* ommpmmv_qr_cuda_function(double* A_h, double* B_h, int m, int n, int num_vectors,
                                                 int submatrix_number, double epsilon, int max_iterations) {
    cublasHandle_t cublas=NULL;
    double *A_d=NULL,*B_d=NULL,*norms_d=NULL,*C_d=NULL,*Q_d=NULL,*Rqr_d=NULL,*w_d=NULL,*v_d=NULL,*X_d=NULL,*QTB_d=NULL,*energy_d=NULL,*B_energy_d=NULL,*Tmp_d=NULL,*window_scores_d=NULL,*partial_scores_d=NULL;
    double *energy_h=NULL,*X_h=NULL,*window_scores_h=NULL;
    int *support_h=NULL,*support_mask_h=NULL,*support_mask_d=NULL,*selected=NULL,*window_atoms_d=NULL,*window_atoms_h=NULL,*partial_atoms_d=NULL;
    OMMPMMV_QR_CUDA_Result* result=NULL; int k=0; double max_res_norm=0.0; const double one=1.0,zero=0.0,minus=-1.0;

    /* In this sliding-window version, submatrix_number is interpreted as the
       number of vectors per subgroup/window. For example, with L=16 and
       submatrix_number=4, the windows are [0..3], [1..4], ..., [12..15]. */
    int window_size = submatrix_number;
    if (window_size < 1) window_size = 1;
    if (window_size > num_vectors) window_size = num_vectors;
    int num_windows = num_vectors - window_size + 1;
    const int selection_threads = 256;
    int num_tiles = div_up_int(n, selection_threads);
    int selected_cap = num_windows;
    if (selected_cap < 1) selected_cap = 1;
    if (selected_cap > max_iterations) selected_cap = max_iterations;
    CUBLAS_CHECK(cublasCreate(&cublas)); CUBLAS_CHECK(cublasSetPointerMode(cublas,CUBLAS_POINTER_MODE_HOST));
    CUDA_CHECK(cudaMalloc((void**)&A_d,(size_t)m*n*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&B_d,(size_t)m*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&norms_d,(size_t)n*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&C_d,(size_t)n*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&Q_d,(size_t)m*max_iterations*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&Rqr_d,(size_t)max_iterations*max_iterations*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&w_d,(size_t)max_iterations*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&v_d,(size_t)m*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&X_d,(size_t)max_iterations*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&QTB_d,(size_t)max_iterations*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&energy_d,(size_t)num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&B_energy_d,(size_t)num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&Tmp_d,(size_t)m*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&support_mask_d,(size_t)n*sizeof(int))); CUDA_CHECK(cudaMalloc((void**)&window_atoms_d,(size_t)num_windows*sizeof(int))); CUDA_CHECK(cudaMalloc((void**)&window_scores_d,(size_t)num_windows*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&partial_atoms_d,(size_t)num_windows*num_tiles*sizeof(int))); CUDA_CHECK(cudaMalloc((void**)&partial_scores_d,(size_t)num_windows*num_tiles*sizeof(double)));
    CUDA_CHECK(cudaMemcpy(A_d,A_h,(size_t)m*n*sizeof(double),cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(B_d,B_h,(size_t)m*num_vectors*sizeof(double),cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemset(support_mask_d,0,(size_t)n*sizeof(int))); CUDA_CHECK(cudaMemset(Rqr_d,0,(size_t)max_iterations*max_iterations*sizeof(double)));
    support_h=(int*)calloc((size_t)max_iterations,sizeof(int)); support_mask_h=(int*)calloc((size_t)n,sizeof(int)); selected=(int*)calloc((size_t)selected_cap,sizeof(int)); window_atoms_h=(int*)malloc((size_t)num_windows*sizeof(int)); window_scores_h=(double*)malloc((size_t)num_windows*sizeof(double)); energy_h=(double*)malloc((size_t)num_vectors*sizeof(double)); if(!support_h||!support_mask_h||!selected||!window_atoms_h||!window_scores_h||!energy_h) goto cleanup;
    mmv_column_norms_kernel<<<div_up_int(n,256),256>>>(A_d,norms_d,m,n); mmv_residual_energy_from_B_kernel<<<div_up_int(num_vectors,256),256>>>(B_d,B_energy_d,m,num_vectors); CUDA_CHECK(cudaMemcpy(energy_d,B_energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(energy_h,energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); max_res_norm=host_max_sqrt_energy(energy_h,num_vectors);
    while(k<max_iterations && max_res_norm>epsilon){
        if(k==0){ CUDA_CHECK(cudaMemcpy(Tmp_d,B_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToDevice)); }
        else { CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,k,num_vectors,m,&one,Q_d,m,B_d,m,&zero,QTB_d,k)); CUDA_CHECK(cudaMemcpy(Tmp_d,B_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToDevice)); CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_N,CUBLAS_OP_N,m,num_vectors,k,&minus,Q_d,m,QTB_d,k,&one,Tmp_d,m)); }
        mmv_clean_residual_columns_kernel<<<div_up_int(num_vectors,256),256>>>(Tmp_d,m,num_vectors,epsilon);
        CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,n,num_vectors,m,&one,A_d,m,Tmp_d,m,&zero,C_d,n));
        mmv_normalize_abs_correlations_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,norms_d,n,num_vectors,1); mmv_zero_supported_rows_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,support_mask_d,n,num_vectors);
        {
            const int threads = selection_threads;
            size_t shared_bytes = (size_t)threads * (sizeof(double) + sizeof(int));
            mmv_sliding_l1_argmax_tile_kernel<<<num_tiles, threads, shared_bytes>>>(
                C_d, support_mask_d, n, num_vectors, window_size, num_windows, num_tiles,
                partial_atoms_d, partial_scores_d);
            mmv_sliding_l1_argmax_finalize_kernel<<<num_windows, threads, shared_bytes>>>(
                partial_atoms_d, partial_scores_d, num_windows, num_tiles,
                window_atoms_d, window_scores_d);
        }
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaMemcpy(window_atoms_h,window_atoms_d,(size_t)num_windows*sizeof(int),cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(window_scores_h,window_scores_d,(size_t)num_windows*sizeof(double),cudaMemcpyDeviceToHost));
        int num_new=compact_selected_windows_host(window_atoms_h,window_scores_h,num_windows,support_mask_h,selected,selected_cap < (max_iterations-k) ? selected_cap : (max_iterations-k)); if(num_new<=0) break;
        for(int i=0;i<num_new && k<max_iterations;++i){ if(!cuda_qr_add_atom(cublas,A_d,selected[i],m,max_iterations,support_h,support_mask_h,&k,Q_d,Rqr_d,w_d,v_d,support_mask_d)) break; }
        CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,k,num_vectors,m,&one,Q_d,m,B_d,m,&zero,QTB_d,k)); mmv_residual_energy_from_QTB_kernel<<<div_up_int(num_vectors,256),256>>>(B_energy_d,QTB_d,energy_d,k,num_vectors); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(energy_h,energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); max_res_norm=host_max_sqrt_energy(energy_h,num_vectors);
    }
    if(k>0 && cuda_qr_final_solve(cublas,Q_d,Rqr_d,B_d,m,k,max_iterations,num_vectors,X_d)!=0) goto cleanup; X_h=(double*)malloc((size_t)k*num_vectors*sizeof(double)); if(k>0) CUDA_CHECK(cudaMemcpy(X_h,X_d,(size_t)k*num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); result=(OMMPMMV_QR_CUDA_Result*)malloc(sizeof(OMMPMMV_QR_CUDA_Result)); result->x_s=X_h; result->support=(int*)malloc((size_t)k*sizeof(int)); if(k>0)memcpy(result->support,support_h,(size_t)k*sizeof(int)); result->k=k; result->residual_energy=max_res_norm*max_res_norm;
cleanup:
    if(!result&&X_h)free(X_h); if(cublas)cublasDestroy(cublas); if(A_d)cudaFree(A_d); if(B_d)cudaFree(B_d); if(norms_d)cudaFree(norms_d); if(C_d)cudaFree(C_d); if(Q_d)cudaFree(Q_d); if(Rqr_d)cudaFree(Rqr_d); if(w_d)cudaFree(w_d); if(v_d)cudaFree(v_d); if(X_d)cudaFree(X_d); if(QTB_d)cudaFree(QTB_d); if(energy_d)cudaFree(energy_d); if(B_energy_d)cudaFree(B_energy_d); if(Tmp_d)cudaFree(Tmp_d); if(support_mask_d)cudaFree(support_mask_d); if(window_atoms_d)cudaFree(window_atoms_d); if(window_scores_d)cudaFree(window_scores_d); if(partial_atoms_d)cudaFree(partial_atoms_d); if(partial_scores_d)cudaFree(partial_scores_d); free(window_atoms_h); free(window_scores_h); free(energy_h); free(support_h); free(support_mask_h); free(selected); return result;
}