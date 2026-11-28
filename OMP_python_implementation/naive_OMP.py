import numpy as np
import bisect as bis
import random

class OMP:
    """Orthogonal Matching Pursuit Algorithm"""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.A_S = None
        self.eps_0 = eps_0
        self.support_size = support_size
        self.shape = A.shape
        self.correlation = np.zeros(self.shape[1])
        self.k = 0
        self.x_s = 0
        self.r = b
        self.S = []

    def _Sweep_(self):
        """Compute correlations between atoms and residual"""
        self.correlation = np.abs(np.dot(self.A.T , self.r)) / np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.correlation[self.S] = 0  # Zero out correlations for already selected atoms
    
    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest correlation"""
        j = int(np.argmax(self.correlation))
        bis.insort(self.S, j)

    def _Update_Provisional_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        self.A_S = self.A[:,self.S]
        self.x_s = np.linalg.lstsq(self.A_S,self.b)[0]

    def _Update_Residual_(self):
        """Update the residual r"""
        self.r = self.b - np.dot(self.A_S,self.x_s)

    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (np.sum(self.r**2) > self.eps_0 and self.k < self.support_size): # Stopping criterion based on residual norm and max iterations
            self._Sweep_()
            self._Update_Support_()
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