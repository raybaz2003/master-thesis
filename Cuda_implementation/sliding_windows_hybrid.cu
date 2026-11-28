// Sliding-window OMMPMMV with incremental QR: atom selection runs on the GPU.
#include "omp_mmv_cuda_common.cuh"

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