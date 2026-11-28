#include "omp_mmv_cuda_common.cuh"

typedef struct { double* x_s; int* support; int k; double residual_energy; } OMPMMV_QR_CUDA_Result;

static int select_ompmmv_atom_host(const double* C, int n, int L, const int* support_mask) {
    int best = -1; double best_score = 0.0;
    for (int atom = 0; atom < n; ++atom) {
        if (support_mask[atom]) continue;
        double score = 0.0; for (int col = 0; col < L; ++col) score += fabs(C[atom + (size_t)col * n]);
        if (best < 0 || score > best_score) { best = atom; best_score = score; }
    }
    return best_score > 0.0 ? best : -1;
}

extern "C"
OMPMMV_QR_CUDA_Result* ompmmv_qr_cuda_function(double* A_h, double* B_h, int m, int n, int num_vectors,
                                               double epsilon, int max_iterations) {
    cublasHandle_t cublas = NULL;
    double *A_d=NULL,*B_d=NULL,*norms_d=NULL,*C_d=NULL,*Q_d=NULL,*Rqr_d=NULL,*w_d=NULL,*v_d=NULL,*X_d=NULL;
    double *QTB_d=NULL,*energy_d=NULL,*B_energy_d=NULL;
    double *C_h=NULL,*energy_h=NULL,*X_h=NULL;
    int *support_h=NULL,*support_mask_h=NULL,*support_mask_d=NULL;
    OMPMMV_QR_CUDA_Result* result=NULL;
    int k=0; double max_res_norm=0.0;
    const double one=1.0, zero=0.0;

    CUBLAS_CHECK(cublasCreate(&cublas)); CUBLAS_CHECK(cublasSetPointerMode(cublas, CUBLAS_POINTER_MODE_HOST));
    CUDA_CHECK(cudaMalloc((void**)&A_d,(size_t)m*n*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&B_d,(size_t)m*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&norms_d,(size_t)n*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&C_d,(size_t)n*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&Q_d,(size_t)m*max_iterations*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&Rqr_d,(size_t)max_iterations*max_iterations*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&w_d,(size_t)max_iterations*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&v_d,(size_t)m*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&X_d,(size_t)max_iterations*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&QTB_d,(size_t)max_iterations*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&energy_d,(size_t)num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&B_energy_d,(size_t)num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&support_mask_d,(size_t)n*sizeof(int)));
    CUDA_CHECK(cudaMemcpy(A_d,A_h,(size_t)m*n*sizeof(double),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(B_d,B_h,(size_t)m*num_vectors*sizeof(double),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(support_mask_d,0,(size_t)n*sizeof(int)));
    CUDA_CHECK(cudaMemset(Rqr_d,0,(size_t)max_iterations*max_iterations*sizeof(double)));
    support_h=(int*)calloc((size_t)max_iterations,sizeof(int)); support_mask_h=(int*)calloc((size_t)n,sizeof(int));
    C_h=(double*)malloc((size_t)n*num_vectors*sizeof(double)); energy_h=(double*)malloc((size_t)num_vectors*sizeof(double));
    if(!support_h||!support_mask_h||!C_h||!energy_h) goto cleanup;
    mmv_column_norms_kernel<<<div_up_int(n,256),256>>>(A_d,norms_d,m,n);
    mmv_residual_energy_from_B_kernel<<<div_up_int(num_vectors,256),256>>>(B_d,B_energy_d,m,num_vectors);
    CUDA_CHECK(cudaMemcpy(energy_d,B_energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(energy_h,energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToHost));
    max_res_norm=host_max_sqrt_energy(energy_h,num_vectors);

    while(k<max_iterations && max_res_norm>epsilon){
        if(k==0){
            CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,n,num_vectors,m,&one,A_d,m,B_d,m,&zero,C_d,n));
        }else{
            // Correlation = A^T * (B - Q(Q^T B)). This GEMM form is robust and saturates GPU better for MMV.
            CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,k,num_vectors,m,&one,Q_d,m,B_d,m,&zero,QTB_d,k));
            double *Tmp_d=NULL; CUDA_CHECK(cudaMalloc((void**)&Tmp_d,(size_t)m*num_vectors*sizeof(double)));
            CUDA_CHECK(cudaMemcpy(Tmp_d,B_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToDevice));
            const double minus=-1.0;
            CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_N,CUBLAS_OP_N,m,num_vectors,k,&minus,Q_d,m,QTB_d,k,&one,Tmp_d,m));
            CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,n,num_vectors,m,&one,A_d,m,Tmp_d,m,&zero,C_d,n));
            cudaFree(Tmp_d);
        }
        mmv_normalize_abs_correlations_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,norms_d,n,num_vectors,1);
        mmv_zero_supported_rows_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,support_mask_d,n,num_vectors);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(C_h,C_d,(size_t)n*num_vectors*sizeof(double),cudaMemcpyDeviceToHost));
        int atom=select_ompmmv_atom_host(C_h,n,num_vectors,support_mask_h); if(atom<0) break;
        if(!cuda_qr_add_atom(cublas,A_d,atom,m,max_iterations,support_h,support_mask_h,&k,Q_d,Rqr_d,w_d,v_d,support_mask_d)) break;
        CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,k,num_vectors,m,&one,Q_d,m,B_d,m,&zero,QTB_d,k));
        mmv_residual_energy_from_QTB_kernel<<<div_up_int(num_vectors,256),256>>>(B_energy_d,QTB_d,energy_d,k,num_vectors);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(energy_h,energy_d,(size_t)num_vectors*sizeof(double),cudaMemcpyDeviceToHost));
        max_res_norm=host_max_sqrt_energy(energy_h,num_vectors);
    }
    if(k>0 && cuda_qr_final_solve(cublas,Q_d,Rqr_d,B_d,m,k,max_iterations,num_vectors,X_d)!=0) goto cleanup;
    X_h=(double*)malloc((size_t)k*num_vectors*sizeof(double)); if(k>0) CUDA_CHECK(cudaMemcpy(X_h,X_d,(size_t)k*num_vectors*sizeof(double),cudaMemcpyDeviceToHost));
    result=(OMPMMV_QR_CUDA_Result*)malloc(sizeof(OMPMMV_QR_CUDA_Result)); result->x_s=X_h; result->support=(int*)malloc((size_t)k*sizeof(int));
    if(k>0) memcpy(result->support,support_h,(size_t)k*sizeof(int)); result->k=k; result->residual_energy=max_res_norm*max_res_norm;
cleanup:
    if(!result&&X_h) free(X_h); if(cublas) cublasDestroy(cublas);
    if(A_d)cudaFree(A_d); if(B_d)cudaFree(B_d); if(norms_d)cudaFree(norms_d); if(C_d)cudaFree(C_d); if(Q_d)cudaFree(Q_d); if(Rqr_d)cudaFree(Rqr_d); if(w_d)cudaFree(w_d); if(v_d)cudaFree(v_d); if(X_d)cudaFree(X_d); if(QTB_d)cudaFree(QTB_d); if(energy_d)cudaFree(energy_d); if(B_energy_d)cudaFree(B_energy_d); if(support_mask_d)cudaFree(support_mask_d);
    free(C_h); free(energy_h); free(support_h); free(support_mask_h); return result;
}
