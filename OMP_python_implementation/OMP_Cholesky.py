import numpy as np
import bisect as bis
import random
import math

class OMP_CHOL_1:
    """Orthogonal Matching Pursuit Algorithm"""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.eps_0 = eps_0
        self.support_size = support_size
        self.shape = A.shape
        self.A_S = None
        self.r = b
        self.k = 0
        self.L = 0
        self.x_s = None
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.S = []

    def _Sweep_(self):
        """Compute correlations between atoms and residual"""
        self.correlation = np.abs(np.dot(self.A.T , self.r)) / self.atom_norms
        self.correlation[self.S] = 0  # Zero out correlations for already selected atoms
    
    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest correlation"""
        self.j = int(np.argmax(np.abs(self.correlation)))
        self.S.append(self.j)
    
    def _Update_L_(self):
        """Update the Cholesky factor L with the new selected atom"""
        phi = self.A[:,self.j].reshape(-1,1)
        if self.k == 0:
            self.L = np.array(np.sqrt(np.dot(phi.T, phi)))
        else:
            v = np.linalg.solve(self.L, np.dot(self.A_S.T, phi))
            norm = math.sqrt((np.dot(phi.T, phi) - np.dot(v.T, v)).item())
            L_top_rows = np.hstack((self.L, np.zeros((self.k, 1))))
            L_low_row = np.append(v.flatten(), norm)
            self.L = np.vstack((L_top_rows, L_low_row))

    def _Update_Provisional_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        # Solve R.T * y = A_S.T * b
        self.A_S = self.A[:,self.S]
        y = np.linalg.solve(self.L, np.dot(self.A_S.T, self.b))
        self.x_s = np.linalg.solve(self.L.T, y)

    def _Update_Residual_(self):
        """Update the residual r"""
        self.r = self.b - np.dot(self.A_S,self.x_s)

    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (np.dot(self.r.T,self.r) > self.eps_0 and self.k < self.support_size): # Stopping criterion based on residual norm and max iterations
            self._Sweep_()
            self._Update_Support_()
            self._Update_L_()
            self._Update_Provisional_Solution_()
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
    
class OMP_CHOL_2:
    """Orthogonal Matching Pursuit Algorithm"""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.eps_0 = eps_0
        self.support_size = support_size
        self.shape = A.shape
        self.A_S = None
        self.r_energy = np.dot(b.T, b).item()
        self.k = 0
        self.L = 0
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.initial_correlation = np.dot(self.A.T, self.b) / self.atom_norms
        self.grammians = np.dot(self.A.T, self.A) / self.atom_norms
        self.S = []

    def _Sweep_(self):
        """Compute correlations between atoms and residual.

        CHOL_2 avoids explicitly forming the residual vector at each iteration.
        Instead, it updates the correlations using:

            A^T r = A^T b - A^T A_S x_S

        and normalizes each atom score by the norm of the corresponding atom.
        """
        if self.k == 0:
            self.correlation = self.initial_correlation.copy()
        else:
            # self.grammians has shape (n, n), with rows normalized by atom norms:
            # grammians[j, s] = <a_j, a_s> / ||a_j||
            # Therefore grammians[:, S] @ x_s gives the normalized contribution
            # of the current approximation to all atom correlations.
            self.correlation = self.initial_correlation - np.dot(
                self.grammians[:, self.S],
                self.x_s
            )

        self.correlation[self.S] = 0  # Zero out correlations for already selected atoms
    
    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest correlation"""
        self.j = int(np.argmax(np.abs(self.correlation)))
        self.S.append(self.j)
    
    def _Update_L_(self):
        """Update the Cholesky factor L with the new selected atom"""
        phi = self.A[:,self.j].reshape(-1,1)
        if self.k == 0:
            self.L = np.array(np.sqrt(np.dot(phi.T, phi)))
        else:
            v = np.linalg.solve(self.L, np.dot(self.A_S.T, phi))
            norm = math.sqrt((np.dot(phi.T, phi) - np.dot(v.T, v)).item())
            L_top_rows = np.hstack((self.L, np.zeros((self.k, 1))))
            L_low_row = np.append(v.flatten(), norm)
            self.L = np.vstack((L_top_rows, L_low_row))

    def _Update_Provisional_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        # Solve R.T * y = A_S.T * b
        self.A_S = self.A[:,self.S]
        self.y = np.linalg.solve(self.L, np.dot(self.A_S.T, self.b))
        self.x_s = np.linalg.solve(self.L.T, self.y)

    def _Update_Residual_(self):
        """Update the residual r"""
        self.r_energy = (np.dot(self.b.T, self.b) - np.dot(self.y.T, self.y)).item()

    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (self.r_energy > self.eps_0 and self.k < self.support_size): # Stopping criterion based on residual norm and max iterations
            self._Sweep_()
            self._Update_Support_()
            self._Update_L_()
            self._Update_Provisional_Solution_()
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