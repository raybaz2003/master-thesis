import OMP_python_implementation.naive_OMP as naive_OMP
import OMP_python_implementation.OMP_QR as OMP_QR
import OMP_python_implementation.OMP_Cholesky as OMP_Cholesky
import OMP_python_implementation.OMP_MIL as OMP_MIL
import matplotlib.pyplot as plt
import numpy as np

np.random.seed()



def plot_OMP_support_prob_normal(m,n,max_sparsity=50):
    """plot the size of the probability of having the correct support in function of the size of the real support set"""


    trials = 500  # Number of trials per sparsity level

    sparsity_levels = range(1, max_sparsity, 5)
    success_rates_naive = []
    success_rates_qr_1 = []
    success_rates_qr_2 = []
    success_rates_chol_1 = []
    success_rates_chol_2 = []
    success_rates_mil = []

    for k in sparsity_levels:
        success_count_naive = 0
        success_count_qr_1 = 0
        success_count_qr_2 = 0
        success_count_chol_1 = 0
        success_count_chol_2 = 0
        success_count_mil = 0

        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)/np.sqrt(m)
            test = np.linalg.norm(A, axis=0)

            # Generate random sparse signal
            x_true = np.zeros((n, 1))
            support = np.random.choice(n, k, replace=False)
            x_true[support] = np.random.randn(k, 1)

            # Generate measurements
            b = A @ x_true

            # Run naive OMP
            omp_naive = naive_OMP.OMP(A, b, eps_0=1e-6, support_size=k)
            x_est_naive = omp_naive.Run()
            support_est_naive = omp_naive.Get_Support()

            # Run OMP with QR_1
            omp_qr_1 = OMP_QR.OMP_QR_1(A, b, eps_0=1e-6, support_size=k)
            x_est_qr_1 = omp_qr_1.Run()
            support_est_qr_1 = omp_qr_1.Get_Support()

            # Run OMP with QR_2
            omp_qr_2 = OMP_QR.OMP_QR_2(A, b, eps_0=1e-6, support_size=k)
            x_est_qr_2 = omp_qr_2.Run()
            support_est_qr_2 = omp_qr_2.Get_Support()

            # Run OMP with Chol_1
            omp_chol_1 = OMP_Cholesky.OMP_CHOL_1(A, b, eps_0=1e-6, support_size=k)
            x_est_chol_1 = omp_chol_1.Run()
            support_est_chol_1 = omp_chol_1.Get_Support()

            # Run OMP with Chol_2
            omp_chol_2 = OMP_Cholesky.OMP_CHOL_1(A, b, eps_0=1e-6, support_size=k)
            x_est_chol_2 = omp_chol_2.Run()
            support_est_chol_2 = omp_chol_2.Get_Support()

            # Run OMP with MIL
            omp_mil = OMP_MIL.OMP_MIL(A, b, eps_0=1e-6, support_size=k)
            x_est_mil = omp_mil.Run()
            support_est_mil = omp_mil.Get_Support()

            # Check if the support is correctly identified
            if set(support.flatten()) == set(support_est_naive):
                success_count_naive += 1
            if set(support.flatten()) == set(support_est_qr_1):
                success_count_qr_1 += 1
            if set(support.flatten()) == set(support_est_qr_2):
                success_count_qr_2 += 1
            if set(support.flatten()) == set(support_est_chol_1):
                success_count_chol_1 += 1
            if set(support.flatten()) == set(support_est_chol_2):
                success_count_chol_2 += 1
            if set(support.flatten()) == set(support_est_mil):
                success_count_mil += 1

        success_rates_naive.append(success_count_naive / trials)
        success_rates_qr_1.append(success_count_qr_1 / trials)
        success_rates_qr_2.append(success_count_qr_2 / trials)
        success_rates_chol_1.append(success_count_chol_1 / trials)
        success_rates_chol_2.append(success_count_chol_2 / trials)
        success_rates_mil.append(success_count_mil / trials)

    # Plotting the results
    plt.figure(figsize=(10, 6))
    plt.plot(sparsity_levels, success_rates_naive, label='Naive OMP', marker='o')
    plt.plot(sparsity_levels, success_rates_qr_1, label='OMP with QR_1', marker='x')
    plt.plot(sparsity_levels, success_rates_qr_2, label='OMP with QR_2', marker='^')
    plt.plot(sparsity_levels, success_rates_chol_1, label='OMP with Chol_1', marker='>')
    plt.plot(sparsity_levels, success_rates_chol_2, label='OMP with Chol_2', marker='<')
    plt.plot(sparsity_levels, success_rates_mil, label='OMP with MIL', marker='v')
    plt.xlabel('Sparsity Level (k)')
    plt.ylabel('Probability of Correct Support Recovery')
    plt.title('OMP Support Recovery Performance')
    plt.legend()
    plt.show()

def plot_OMP_reconstruction_error_normal(m,n,max_sparsity=50):
    """plot the size of the reconstruction error in function of the size of the real support set"""


    trials = 500  # Number of trials per sparsity level

    sparsity_levels = range(1, max_sparsity, 5)
    reconstruction_errors_naive = []
    reconstruction_errors_qr_1 = []
    reconstruction_errors_qr_2 = []
    reconstruction_errors_chol_1 = []
    reconstruction_errors_chol_2 = []

    for k in sparsity_levels:
        total_error_naive = 0
        total_error_qr_1 = 0
        total_error_qr_2 = 0
        total_error_chol_1 = 0
        total_error_chol_2 = 0

        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)

            # Generate random sparse signal
            x_true = np.zeros((n, 1))
            support = np.random.choice(n, k, replace=False)
            x_true[support] = np.random.randn(k, 1)

            # Generate measurements
            b = A @ x_true

            # Run naive OMP
            omp_naive = naive_OMP.OMP(A, b, eps_0=1e-6, support_size=k)
            x_est_naive = omp_naive.Run()

            # Run OMP with QR_1
            omp_qr_1 = OMP_QR.OMP_QR_1(A, b, eps_0=1e-6, support_size=k)
            x_est_qr_1 = omp_qr_1.Run()

            # Run OMP with QR_2
            omp_qr_2 = OMP_QR.OMP_QR_2(A, b, eps_0=1e-6, support_size=k)
            x_est_qr_2 = omp_qr_2.Run()

            # Run OMP with Chol_1
            omp_chol_1 = OMP_Cholesky.OMP_CHOL_1(A, b, eps_0=1e-6, support_size=k)
            x_est_chol_1 = omp_chol_1.Run()

            # Run OMP with Chol_2
            omp_chol_2 = OMP_Cholesky.OMP_CHOL_2(A, b, eps_0=1e-6, support_size=k)
            x_est_chol_2 = omp_chol_2.Run()

            # Compute reconstruction errors
            total_error_naive += np.linalg.norm(x_est_naive - x_true)
            total_error_qr_1 += np.linalg.norm(x_est_qr_1 - x_true)
            total_error_qr_2 += np.linalg.norm(x_est_qr_2 - x_true)
            total_error_chol_1 += np.linalg.norm(x_est_chol_1 - x_true)
            total_error_chol_2 += np.linalg.norm(x_est_chol_2 - x_true)

        reconstruction_errors_naive.append(total_error_naive / trials)
        reconstruction_errors_qr_1.append(total_error_qr_1 / trials)
        reconstruction_errors_qr_2.append(total_error_qr_2 / trials)
        reconstruction_errors_chol_1.append(total_error_chol_1 / trials)
        reconstruction_errors_chol_2.append(total_error_chol_2 / trials)

    # Plotting the results
    plt.figure(figsize=(10, 6))
    plt.plot(sparsity_levels, reconstruction_errors_naive, label='Naive OMP', marker='o')
    plt.plot(sparsity_levels, reconstruction_errors_qr_1, label='OMP with QR_1', marker='x')
    plt.plot(sparsity_levels, reconstruction_errors_qr_2, label='OMP with QR_2', marker='^')
    plt.plot(sparsity_levels, reconstruction_errors_chol_1, label='OMP with Chol_1', marker='>')
    plt.plot(sparsity_levels, reconstruction_errors_chol_2, label='OMP with Chol_2', marker='<')
    plt.xlabel('Sparsity Level (k)')
    plt.ylabel('Average Reconstruction Error')
    plt.title('OMP Reconstruction Error Performance')
    plt.legend()
    plt.show()

def plot_OMP_time_complexity_normal(m,n,max_sparsity=50):
    """plot the time complexity in function of the size of the real support set"""
    import time

    trials = 1000  # Number of trials per sparsity level

    sparsity_levels = range(1, max_sparsity, 2)
    times_naive = []
    times_qr_1 = []
    times_qr_2 = []
    times_chol_1 = []

    for k in sparsity_levels:
        total_time_naive = 0
        total_time_qr_1 = 0
        total_time_qr_2 = 0
        total_time_chol_1 = 0

        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)

            # Generate random sparse signal
            x_true = np.zeros((n, 1))
            support = np.random.choice(n, k, replace=False)
            x_true[support] = np.random.randn(k, 1)

            # Generate measurements
            b = A @ x_true

            # Time naive OMP
            start_time = time.time()
            omp_naive = naive_OMP.OMP(A, b, eps_0=1e-6,support_size=k)
            omp_naive.Run()
            total_time_naive += time.time() - start_time

            # Time OMP with QR_1
            start_time = time.time()
            omp_qr_1 = OMP_QR.OMP_QR_1(A, b, eps_0=1e-6,support_size=k)
            omp_qr_1.Run()
            total_time_qr_1 += time.time() - start_time

            # Time OMP with QR_2
            start_time = time.time()
            omp_qr_2 = OMP_QR.OMP_QR_2(A, b, eps_0=1e-6,support_size=k)
            omp_qr_2.Run()
            total_time_qr_2 += time.time() - start_time

            # Time OMP with Chol_1
            start_time = time.time()
            omp_chol_1 = OMP_Cholesky.OMP_CHOL_1(A, b, eps_0=1e-6,support_size=k)
            omp_chol_1.Run()
            total_time_chol_1 += time.time() - start_time       

        times_naive.append(total_time_naive / trials)
        times_qr_1.append(total_time_qr_1 / trials)
        times_qr_2.append(total_time_qr_2 / trials)
        times_chol_1.append(total_time_chol_1 / trials)

    # Plotting the results
    plt.figure(figsize=(10, 6))
    plt.plot(sparsity_levels, times_naive, label='Naive OMP', marker='o')
    plt.plot(sparsity_levels, times_qr_1, label='OMP with QR_1', marker='x')
    plt.plot(sparsity_levels, times_qr_2, label='OMP with QR_2', marker='^')
    plt.plot(sparsity_levels, times_chol_1, label='OMP with Chol_1', marker='>')
    plt.xlabel('Sparsity Level (k)')
    plt.ylabel('Average Time (seconds)')
    plt.title('OMP Time Complexity')
    plt.legend()
    plt.savefig('results/OMP_time_complexity.png')
    print("Figure saved in results/OMP_time_complexity.png")


#plot_OMP_support_prob_normal(80,120,40)
#plot_OMP_reconstruction_error_normal(80,120,40)
plot_OMP_time_complexity_normal(80,120,40)