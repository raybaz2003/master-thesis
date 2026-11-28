import numpy as np
import bisect as bis
import math
import random
from scipy.linalg import solve_triangular

class OMP_QR_1:
    """Orthogonal Matching Pursuit Algorithm using QR decomposition"""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.A_S = None
        self.eps_0_squared = eps_0**2
        self.support_size = support_size
        self.shape = A.shape
        self.correlation = np.zeros(self.shape[1])
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.k = 0
        self.x_s = 0
        self.r_energy = float(np.sum(b**2))
        self.j = None
        self.S = []
        #QR decomposition of A
        self.Q = None
        self.R = None
        self.q = None

    def _Sweep_(self):
        """Compute or update correlations (inner products) using Eq. (19)."""
        # TODO: recompute the correlation from the explicit residual every 5-10 iterations
        # to limit the round-off drift of the incremental update.
        # Precompute atom norms (assuming columns are not normalized)
        if self.k == 0:
            # Initial computation: I_0(n) = <b, φ_n> / ||φ_n||
            self.correlation = np.dot(self.A.T, self.b) / self.atom_norms
        else:
            # Update correlations: I_k(n) = I_{k-1}(n) - <b, q_k> * <q_k, φ_n> / ||φ_n||
            uq = np.dot(self.q.T, self.b).item()
            qA = np.dot(self.A.T, self.q)
            self.correlation = self.correlation - uq * qA / self.atom_norms
        # Zero out already selected atoms
        self.correlation[self.S] = 0

    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest correlation"""
        self.j = int(np.argmax(np.abs(self.correlation))) 
        self.S.append(self.j)

    def _Update_QR_(self):
        phi = self.A[:, self.j].reshape(-1, 1)
        norm_phi = np.linalg.norm(phi)

        if self.k == 0:
            # First atom: initialize Q and R
            self.q = phi / norm_phi
            self.Q = self.q
            self.R = np.array([[norm_phi]])
        else:
            # Compute projection of phi on existing Q
            w = np.dot(self.Q.T, phi)
            v = phi - np.dot(self.Q, w)
            norm = math.sqrt(norm_phi**2 - np.linalg.norm(w)**2)

            # Add new orthonormal column to Q
            self.q = v / norm
            self.Q = np.concatenate((self.Q, self.q), axis=1)

            # Update R matrix
            R_new = np.zeros((self.k + 1, self.k + 1))
            R_new[:self.k, :self.k] = self.R
            R_new[:self.k, self.k] = w.flatten()
            R_new[self.k, self.k] = norm
            self.R = R_new

    def _Update_Residual_(self):
        """Update the residual r"""
        qTb = np.dot(self.q.T, self.b).item()
        self.r_energy = self.r_energy - qTb * qTb

    def _Compute_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        # Solve R.T * y = A_S.T * b
        A_S = np.dot(self.Q,self.R)
        y = np.linalg.solve(self.R.T, np.dot(A_S.T, self.b))
        self.x_s = np.linalg.solve(self.R, y)


    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (self.r_energy > self.eps_0_squared and self.k < self.support_size): # Stopping criterion based on residual norm and max iterations
            self._Sweep_()
            self._Update_Support_()
            self._Update_QR_()
            self._Update_Residual_()
            self.k += 1
        self._Compute_Solution_()
        x = np.zeros((self.shape[1],1))
        x[self.S] = self.x_s
        return x
    
    def Get_Support(self):
        """Get the selected support set"""
        return self.S
    
    def Get_Iteration(self):
        """Get the number of iterations performed"""
        return self.k
    
class OMP_QR_2:
    """Orthogonal Matching Pursuit Algorithm using QR decomposition"""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.A_S = None
        self.eps_0_squared = eps_0**2
        self.support_size = support_size
        self.shape = A.shape
        self.correlation = None
        self.x_s = 0
        self.r_energy = float(np.sum(b**2))
        self.j = None
        self.S = []
        self.k = 0
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.initial_correlation = np.dot(self.A.T,self.b) / self.atom_norms
        self.grammians = np.dot(self.A.T,self.A) / self.atom_norms.T
        #QR decomposition of A
        self.Q = None
        self.R = None

    def _Sweep_(self):
        """Compute correlations between atoms and residual"""
        if self.k == 0:
            self.correlation = self.initial_correlation
        else:
            self.correlation = self.initial_correlation - np.dot(self.grammians[self.S,:].T,self.x_s)
        self.correlation[self.S] = 0  # Zero out correlations for already selected atoms

    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest correlation"""
        self.j = int(np.argmax(np.abs(self.correlation))) 
        self.S.append(self.j)

    def _Update_QR_(self):
        phi = self.A[:, self.j].reshape(-1, 1)
        norm_phi = np.linalg.norm(phi)

        if self.k == 0:
            # First atom: initialize Q and R
            q = phi / norm_phi
            self.Q = q
            self.R = np.array([[norm_phi]])
        else:
            # Compute projection of phi on existing Q
            w = np.dot(self.Q.T, phi)
            v = phi - np.dot(self.Q, w)
            norm = math.sqrt(norm_phi**2 - np.linalg.norm(w)**2)

            # Add new orthonormal column to Q
            q = v / norm
            self.Q = np.concatenate((self.Q, q), axis=1)

            # Update R matrix
            R_new = np.zeros((self.k + 1, self.k + 1))
            R_new[:self.k, :self.k] = self.R
            R_new[:self.k, self.k] = w.flatten()
            R_new[self.k, self.k] = norm
            self.R = R_new

    def _Compute_Provisional_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        # Solve R.T * y = A_S.T * b
        A_S = self.A[:,self.S]
        self.y = np.linalg.solve(self.R.T, np.dot(A_S.T, self.b))
        self.x_s = np.linalg.solve(self.R, self.y)

    def _Update_Residual_(self):
        """Update the residual r"""
        self.r_energy = (np.dot(self.b.T, self.b) - np.dot(self.y.T, self.y)).item()


    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (self.r_energy > self.eps_0_squared and self.k < self.support_size): # Stopping criterion based on residual norm and max iterations
            self._Sweep_()
            self._Update_Support_()
            self._Update_QR_()
            self._Compute_Provisional_Solution_()
            self._Update_Residual_()
            self.k += 1
        x = np.zeros((self.shape[1],1))
        x[self.S] = self.x_s
        return x
    
    def Get_Support(self):
        """Get the selected support set"""
        return self.S
    
    def Get_Iteration(self):
        """Get the number of iterations performed"""
        return self.k


def omp_qr_python(A, b, epsilon=1e-6, max_iterations=None):
    """
    Functional wrapper for OMP_QR class.
    
    Parameters:
    -----------
    A : numpy.ndarray
        Dictionary matrix of shape (m, n)
    b : numpy.ndarray
        Signal vector of shape (m,) or (m, 1)
    epsilon : float
        Residual energy threshold for stopping criterion
    max_iterations : int, optional
        Maximum number of iterations (default: min(m, n))
    
    Returns:
    --------
    x_s : numpy.ndarray
        Sparse solution vector coefficients
    support : numpy.ndarray
        Indices of selected atoms
    k : int
        Number of iterations performed
    residual_energy : float
        Final residual energy
    """
    # Ensure b is 2D
    if b.ndim == 1:
        b = b.reshape(-1, 1)
    
    m, n = A.shape
    if max_iterations is None:
        max_iterations = min(m, n)
    
    # Create OMP instance and run
    omp = OMP_QR_1(A, b, epsilon, max_iterations)
    omp.Run()
    
    # Extract results
    support = np.array(omp.Get_Support(), dtype=np.int32)
    k = omp.Get_Iteration()
    x_s = omp.x_s.flatten() if hasattr(omp.x_s, 'flatten') else omp.x_s
    residual_energy = omp.r_energy
    
    return x_s, support, k, residual_energy
    

