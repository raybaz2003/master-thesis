import matplotlib.pyplot as plt
import numpy as np
from OMP_python_implementation import naive_OMP, OMMP, OMP_QR

def plot_OMP_OMMP(m,n,max_sparsity=50, num_vectors=4):
    """plot the time complexity in function of the size of the real support set"""
    import time

    trials = 500  # Number of trials per sparsity level

    sparsity_levels = range(1, max_sparsity, 2)
    times_OMP = []
    times_OMP_QR = []
    times_OMMP = []
    recovery_rates_OMP = []
    recovery_rates_OMP_QR = []
    recovery_rates_OMMP = []
    avg_iterations_ratio_OMMP = []


    for k in sparsity_levels:
        total_time_OMP = 0
        total_time_OMP_QR = 0
        total_time_OMMP = 0
        successful_recoveries_OMP = 0
        successful_recoveries_OMP_QR = 0
        successful_recoveries_OMMP = 0
        iterations_OMMP = 0

        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)

            # Generate num_vectors random sparse signals with the same support
            X_true = np.zeros((n, num_vectors))
            support = np.random.choice(n, k, replace=False)
            for i in range(num_vectors):
                X_true[support, i] = np.random.randn(k)

            # Generate measurements
            B = A @ X_true

            # Time naive OMP for a single vector
            start_time = time.time()
            omp = naive_OMP.OMP(A, B[:,0:1], eps_0=1e-6, support_size=k) ### Only one column of B
            omp.Run()
            total_time_OMP += time.time() - start_time
            support_est_OMP = omp.Get_Support()
            if set(support_est_OMP) == set(support):
                successful_recoveries_OMP += 1
            
            # Time OMP with QR for a single vector
            start_time = time.time()
            omp_qr = OMP_QR.OMP_QR_1(A, B[:,0:1], eps_0=1e-6, support_size=k) ### Only one column of B
            omp_qr.Run()
            total_time_OMP_QR += time.time() - start_time
            support_est_OMP_QR = omp_qr.Get_Support()
            if set(support_est_OMP_QR) == set(support):
                successful_recoveries_OMP_QR += 1

            # Time OMMP
            start_time = time.time()
            ommp = OMMP.OMMP(A, B, eps_0=1e-6, support_size=k)
            ommp.Run()
            total_time_OMMP += time.time() - start_time
            support_est_OMMP = ommp.Get_Support()
            if set(support_est_OMMP) == set(support):
                successful_recoveries_OMMP += 1
            iterations_OMMP += ommp.Get_Iterations()

        times_OMP.append(total_time_OMP / trials)
        times_OMP_QR.append(total_time_OMP_QR / trials)
        times_OMMP.append(total_time_OMMP / trials)
        recovery_rates_OMP.append(successful_recoveries_OMP / trials)
        recovery_rates_OMP_QR.append(successful_recoveries_OMP_QR / trials)
        recovery_rates_OMMP.append(successful_recoveries_OMMP / trials)
        avg_iterations_ratio_OMMP.append(iterations_OMMP / (trials * k))
    # Plotting the results
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    ax1.plot(sparsity_levels, times_OMP, label='Naive OMP', marker='o')
    ax1.plot(sparsity_levels, times_OMP_QR, label='OMP with QR', marker='s')
    ax1.plot(sparsity_levels, times_OMMP, label='OMMP', marker='x')
    ax1.set_xlabel('Sparsity Level (k)')
    ax1.set_ylabel('Average Time (seconds)')
    ax1.set_title('OMP vs OMMP Time Complexity')
    ax1.legend()
    fig1.savefig('results/OMP_vs_OMMP_time_complexity.png')
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    ax2.plot(sparsity_levels, recovery_rates_OMP, label='Naive OMP', marker='o')
    ax2.plot(sparsity_levels, recovery_rates_OMP_QR, label='OMP with QR', marker='s')
    ax2.plot(sparsity_levels, recovery_rates_OMMP, label='OMMP', marker='x')
    ax2.set_xlabel('Sparsity Level (k)')
    ax2.set_ylabel('Support Recovery Rate')
    ax2.set_title('OMP vs OMMP Support Recovery')
    ax2.legend()
    fig2.savefig('results/OMP_vs_OMMP_support_recovery.png')
    fig3, ax3 = plt.subplots(figsize=(10, 6))
    ax3.plot(sparsity_levels, avg_iterations_ratio_OMMP, label='OMMP', marker='x')
    ax3.set_xlabel('Sparsity Level (k)')
    ax3.set_ylabel('Average Iterations Ratio')
    ax3.set_title('OMMP Average Iterations Ratio')
    ax3.legend()
    fig3.savefig('results/OMMP_average_iterations.png')
    print("Figures saved in results/OMP_vs_OMMP_time_complexity.png, results/OMP_vs_OMMP_support_recovery.png, and results/OMMP_average_iterations.png")

if __name__ == "__main__":
    plot_OMP_OMMP(m=256, n=1024, max_sparsity=64, num_vectors=16)