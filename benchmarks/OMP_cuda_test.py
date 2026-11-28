import ctypes
import numpy as np
from ctypes import POINTER, c_double, c_int
import OMP_python_implementation.naive_OMP as naive_OMP
import time
import matplotlib.pyplot as plt

# Load the compiled C library
lib = ctypes.CDLL('./ctypes/naive_OMP_cuda.so')

# Define function signatures
lib.omp_naive_function.argtypes = [
    POINTER(c_double),  # A
    POINTER(c_double),  # b
    c_int,              # m
    c_int,              # n
    c_double,           # epsilon
    c_int               # max_iterations
]
###Return OMP_Result structure
class OMP_Result(ctypes.Structure):
    _fields_ = [("x_s", POINTER(c_double)),
                ("support", POINTER(c_int)),
                ("k", c_int),
                ("residual_norm", c_double)]
    
lib.omp_naive_function.restype = POINTER(OMP_Result)

def plot_OMP(m,n,max_sparsity=50):
    """plot the support recovery rate in function of the size of the real support set"""

    trials = 500

    sparsity_levels = range(1, max_sparsity, 5)
    times_python = []
    times_c = []
    success_rates_python = []
    success_rates_c = []
    final_residuals_python = []
    final_residuals_c = []
    reconstruction_errors_python = []
    reconstruction_errors_c = []

    for k in sparsity_levels:
        success_count_python = 0.0
        success_count_c = 0.0
        total_time_python = 0.0
        total_time_c = 0.0
        sum_residual_python = 0.0
        sum_residual_c = 0.0
        sum_error_python = 0.0
        sum_error_c = 0.0

        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)

            A_for_lapack = np.asfortranarray(A, dtype=np.float64)
            A_c = A_for_lapack.ctypes.data_as(POINTER(c_double))

            # Generate random sparse signal
            x_true = np.zeros((n, 1))
            support = np.random.choice(n, k, replace=False)
            x_true[support] = np.random.randn(k, 1)

            # Generate measurements
            b = A @ x_true
            b_c = b.astype(np.float64).ctypes.data_as(POINTER(c_double))

            # Run naive OMP python
            start_time_python = time.time()
            omp_python = naive_OMP.OMP(A, b, eps_0=1e-6, support_size=k)
            x_estomp_python = omp_python.Run()
            total_time_python += time.time() - start_time_python
            support_est_python = omp_python.Get_Support()
            ###copute residual norm
            residual_python = omp_python.r
            residual_python = np.linalg.norm(residual_python)
            error_python = np.linalg.norm(x_true - x_estomp_python)
            sum_residual_python += residual_python
            sum_error_python += error_python

            # Run OMP C
            start_time = time.time()
            result_c = lib.omp_naive_function(A_c, b_c, m, n, 1e-6, k)
            time_taken = time.time() - start_time
            support_est_c = [result_c.contents.support[i] for i in range(result_c.contents.k)]
            x_s_est_c = [result_c.contents.x_s[i] for i in range(result_c.contents.k)]
            x_est_c = np.zeros((n, 1))
            for i, idx in enumerate(support_est_c):
                x_est_c[idx] = x_s_est_c[i]
            residual_c = result_c.contents.residual_norm
            error_c = np.linalg.norm(x_true - x_est_c)
            total_time_c += time_taken
            sum_residual_c += residual_c
            sum_error_c += error_c
            
            # Check if the support is correctly identified
            if set(support_est_python) == set(support):
                success_count_python += 1
            if set(support_est_c) == set(support):
                success_count_c += 1

        success_rates_python.append(success_count_python / trials)
        success_rates_c.append(success_count_c / trials)
        times_python.append(total_time_python / trials)
        times_c.append(total_time_c / trials)
        final_residuals_python.append(sum_residual_python / trials)
        final_residuals_c.append(sum_residual_c / trials)
        reconstruction_errors_python.append(sum_error_python / trials)
        reconstruction_errors_c.append(sum_error_c / trials)

    # Plotting the results
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(sparsity_levels, times_python, label='Naive OMP with Python', marker='o')
    ax1.plot(sparsity_levels, times_c, label='Naive OMP with Cuda', marker='x')
    ax1.set_xlabel('Sparsity Level (k)')
    ax1.set_ylabel('Average Time (seconds)')
    ax1.set_title('OMP Time Complexity')
    ax1.legend()
    fig1.savefig('./results/python_vs_cuda/omp_naive_cuda_vs_python_time.png', dpi=300)
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(sparsity_levels, success_rates_python, label='Naive OMP with Python', marker='o')
    ax2.plot(sparsity_levels, success_rates_c, label='Naive OMP with Cuda', marker='x')
    ax2.set_xlabel('Sparsity Level (k)')
    ax2.set_ylabel('Support Recovery Rate')
    ax2.set_title('OMP Support Recovery Rate')
    ax2.legend()
    fig2.savefig('./results/python_vs_cuda/omp_naive_cuda_vs_python_support_recovery.png', dpi=300)
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.plot(sparsity_levels, final_residuals_python, label='Naive OMP with Python', marker='o')
    ax3.plot(sparsity_levels, final_residuals_c, label='Naive OMP with Cuda', marker='x')
    ax3.set_xlabel('Sparsity Level (k)')
    ax3.set_ylabel('Final Residual Norm')
    ax3.set_title('OMP Final Residual Norm')
    ax3.legend()
    fig3.savefig('./results/python_vs_cuda/omp_naive_cuda_vs_python_final_residual.png', dpi=300)
    fig4, ax4 = plt.subplots(figsize=(10, 6))
    ax4.plot(sparsity_levels, reconstruction_errors_python, label='Naive OMP with Python', marker='o')
    ax4.plot(sparsity_levels, reconstruction_errors_c, label='Naive OMP with Cuda', marker='x')
    ax4.set_xlabel('Sparsity Level (k)')
    ax4.set_ylabel('Reconstruction Error (L2 Norm)')
    ax4.set_title('OMP Reconstruction Error')
    ax4.legend()
    fig4.savefig('./results/python_vs_cuda/omp_naive_cuda_vs_python_reconstruction_error.png', dpi=300)
    print("Plots saved to ./results/python_vs_cuda/")
    plt.close()

# Example usage
if __name__ == "__main__":
    m , n = 256, 1024
    plot_OMP(m, n, max_sparsity=128)
