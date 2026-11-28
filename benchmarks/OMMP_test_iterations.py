import matplotlib.pyplot as plt
import numpy as np
from OMP_python_implementation import naive_OMP, OMMP, OMP_QR

def plot_OMP_OMMP(m,n,max_sparsity=50, num_vectors=4):
    """plot the time complexity in function of the size of the real support set"""

    trials = 500  # Number of trials per sparsity level

    vectors_size_levels = list(range(1, num_vectors+1, 2))

    sparsity_levels = range(1, max_sparsity, 2)
    avg_iterations_ratio_OMMP = [[] for _ in vectors_size_levels]

    for k in sparsity_levels:
        iterations_OMMP = [0 for _ in vectors_size_levels]
        for _ in range(trials):
            # Generate random measurement matrix
            A = np.random.randn(m, n)

            # Generate num_vectors random sparse signals with the same support
            X_true = np.zeros((n, num_vectors))
            support = np.random.choice(n, k, replace=False)
            for j in range(num_vectors):
                X_true[support, j] = np.random.randn(k)

            # Generate measurements
            B = A @ X_true
            
            # Get OMMP iterations
            for i in range(len(vectors_size_levels)):
                ommp = OMMP.OMMP(A, B[:, :vectors_size_levels[i]], eps_0=1e-6, support_size=k)
                ommp.Run()
                iterations_OMMP[i] += ommp.Get_Iterations()
        ###append to the corrsponding list of avg_iterations the average iterations ratio
        for i in range(len(vectors_size_levels)):
            avg_iterations_ratio_OMMP[i].append(iterations_OMMP[i] / (trials * k))
    # For each number of vectors, plot the average iterations ratio depending on sparsity levels
    for i in range(len(vectors_size_levels)):
        plt.plot(sparsity_levels, avg_iterations_ratio_OMMP[i], label=f'OMMP (num_vectors={vectors_size_levels[i]})', marker='x')
    plt.xlabel('Sparsity Level (k)')
    plt.ylabel('Average Iterations Ratio')
    plt.title('OMMP Average Iterations Ratio')
    plt.legend()
    plt.savefig(f'results/OMMP_iterations/OMMP_average_iterations.png')
    print(f"Figure saved in results/OMMP_iterations/OMMP_average_iterations.png")
    
if __name__ == "__main__":
    plot_OMP_OMMP(m=256, n=1024, max_sparsity=64, num_vectors=16)