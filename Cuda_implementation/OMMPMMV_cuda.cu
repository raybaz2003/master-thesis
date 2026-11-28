#include "omp_mmv_cuda_common.cuh"

typedef struct { double* x_s; int* support; int k; double residual_norm; } OMMPMMV_CUDA_Result;

static int select_ommpmmv_atoms_host(const double* C, int n, int L, int submatrix_number, const int* support_mask, int* selected, int max_new) {
    if (submatrix_number < 1) submatrix_number = 1;
    if (submatrix_number > L) submatrix_number = L;
    int sub_size = L / submatrix_number;
    int count = 0;
    for (int block = 0; block < submatrix_number && count < max_new; ++block) {
        int start = block * sub_size;
        int end = (block == submatrix_number - 1) ? L : (block + 1) * sub_size;
        int best = -1; double best_score = 0.0;
        for (int atom = 0; atom < n; ++atom) {
            if (support_mask[atom]) continue;
            double score = 0.0; for (int col = start; col < end; ++col) score += fabs(C[atom + (size_t)col * n]);
            if (best < 0 || score > best_score) { best = atom; best_score = score; }
        }
        if (best >= 0 && best_score > 0.0) {
            int duplicate = 0; for (int i=0;i<count;++i) if(selected[i]==best){duplicate=1;break;}
            if(!duplicate) selected[count++] = best;
        }
    }
    return count;
}

extern "C"
OMMPMMV_CUDA_Result* ommpmmv_cuda_function(double* A_h, double* B_h, int m, int n, int num_vectors,
                                           int submatrix_number, double epsilon, int max_iterations) {
    cublasHandle_t cublas=NULL; cusolverDnHandle_t solver=NULL;
    double *A_d=NULL,*B_d=NULL,*Res_d=NULL,*norms_d=NULL,*C_d=NULL,*A_S_d=NULL,*X_d=NULL;
    double *C_h=NULL,*Res_h=NULL,*X_h=NULL; int *support_h=NULL,*support_mask_h=NULL,*support_mask_d=NULL,*selected=NULL;
    OMMPMMV_CUDA_Result* result=NULL; int k=0; double residual_norm=0.0; const double one=1.0,zero=0.0,minus=-1.0;
    int selected_cap = submatrix_number;
    if (selected_cap < 1) selected_cap = 1;
    if (selected_cap > num_vectors) selected_cap = num_vectors;
    if (selected_cap > max_iterations) selected_cap = max_iterations;
    CUBLAS_CHECK(cublasCreate(&cublas)); CUSOLVER_CHECK(cusolverDnCreate(&solver)); CUBLAS_CHECK(cublasSetPointerMode(cublas,CUBLAS_POINTER_MODE_HOST));
    CUDA_CHECK(cudaMalloc((void**)&A_d,(size_t)m*n*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&B_d,(size_t)m*num_vectors*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&Res_d,(size_t)m*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&norms_d,(size_t)n*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&C_d,(size_t)n*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&A_S_d,(size_t)m*max_iterations*sizeof(double)));
    CUDA_CHECK(cudaMalloc((void**)&X_d,(size_t)max_iterations*num_vectors*sizeof(double))); CUDA_CHECK(cudaMalloc((void**)&support_mask_d,(size_t)n*sizeof(int)));
    CUDA_CHECK(cudaMemcpy(A_d,A_h,(size_t)m*n*sizeof(double),cudaMemcpyHostToDevice)); CUDA_CHECK(cudaMemcpy(B_d,B_h,(size_t)m*num_vectors*sizeof(double),cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(Res_d,B_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToDevice)); CUDA_CHECK(cudaMemset(support_mask_d,0,(size_t)n*sizeof(int)));
    support_h=(int*)calloc((size_t)max_iterations,sizeof(int)); support_mask_h=(int*)calloc((size_t)n,sizeof(int)); selected=(int*)calloc((size_t)selected_cap,sizeof(int));
    C_h=(double*)malloc((size_t)n*num_vectors*sizeof(double)); Res_h=(double*)malloc((size_t)m*num_vectors*sizeof(double)); if(!support_h||!support_mask_h||!selected||!C_h||!Res_h) goto cleanup;
    mmv_column_norms_kernel<<<div_up_int(n,256),256>>>(A_d,norms_d,m,n); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(Res_h,Res_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); residual_norm=host_max_residual_norm(Res_h,m,num_vectors);
    while(k<max_iterations && residual_norm>epsilon){
        CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_T,CUBLAS_OP_N,n,num_vectors,m,&one,A_d,m,Res_d,m,&zero,C_d,n));
        mmv_normalize_abs_correlations_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,norms_d,n,num_vectors,1); mmv_zero_supported_rows_kernel<<<div_up_int(n*num_vectors,256),256>>>(C_d,support_mask_d,n,num_vectors);
        CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(C_h,C_d,(size_t)n*num_vectors*sizeof(double),cudaMemcpyDeviceToHost));
        int num_new=select_ommpmmv_atoms_host(C_h,n,num_vectors,submatrix_number,support_mask_h,selected,selected_cap < (max_iterations-k) ? selected_cap : (max_iterations-k)); if(num_new<=0) break;
        for(int i=0;i<num_new && k<max_iterations;++i){ support_h[k++]=selected[i]; support_mask_h[selected[i]]=1; int oi=1; CUDA_CHECK(cudaMemcpy(support_mask_d+selected[i],&oi,sizeof(int),cudaMemcpyHostToDevice)); }
        if(cuda_build_A_S(cublas,A_d,m,support_h,k,A_S_d)!=0) goto cleanup; if(cuda_solve_lstsq_multi_rhs(solver,cublas,A_S_d,B_d,m,k,num_vectors,X_d)!=0) goto cleanup;
        CUDA_CHECK(cudaMemcpy(Res_d,B_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToDevice)); CUBLAS_CHECK(cublasDgemm(cublas,CUBLAS_OP_N,CUBLAS_OP_N,m,num_vectors,k,&minus,A_S_d,m,X_d,k,&one,Res_d,m));
        mmv_clean_residual_columns_kernel<<<div_up_int(num_vectors,256),256>>>(Res_d,m,num_vectors,epsilon); CUDA_CHECK(cudaDeviceSynchronize()); CUDA_CHECK(cudaMemcpy(Res_h,Res_d,(size_t)m*num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); residual_norm=host_max_residual_norm(Res_h,m,num_vectors);
    }
    X_h=(double*)malloc((size_t)k*num_vectors*sizeof(double)); if(k>0) CUDA_CHECK(cudaMemcpy(X_h,X_d,(size_t)k*num_vectors*sizeof(double),cudaMemcpyDeviceToHost)); result=(OMMPMMV_CUDA_Result*)malloc(sizeof(OMMPMMV_CUDA_Result)); result->x_s=X_h; result->support=(int*)malloc((size_t)k*sizeof(int)); if(k>0)memcpy(result->support,support_h,(size_t)k*sizeof(int)); result->k=k; result->residual_norm=residual_norm;
cleanup:
    if(!result&&X_h)free(X_h); if(cublas)cublasDestroy(cublas); if(solver)cusolverDnDestroy(solver); if(A_d)cudaFree(A_d); if(B_d)cudaFree(B_d); if(Res_d)cudaFree(Res_d); if(norms_d)cudaFree(norms_d); if(C_d)cudaFree(C_d); if(A_S_d)cudaFree(A_S_d); if(X_d)cudaFree(X_d); if(support_mask_d)cudaFree(support_mask_d); free(C_h); free(Res_h); free(support_h); free(support_mask_h); free(selected); return result;
}
