import numpy as np

class OMMPMMV:
    """THE OMMP class will be used to reduce the size of A in case we have many vectors with close similarity in support
    The simple OMP algorithm will thenn be applied on the vectors individually with this reduced A."""
    def __init__(self,A,B,eps_0,support_size,submatrix_number=1):
        self.A = A
        self.B = B
        self.eps_0 = eps_0
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        self.support_size = support_size
        self.correlation = None
        self.A_s = None
        self.iterations = 0
        self.residuals = B
        self.num_vectors = B.shape[1] ### Number of measurement vectors
        self.num_of_atoms = A.shape[1] ### Number of atoms
        self.submatrix_number = submatrix_number
        self.submatrix_size = int(self.num_vectors / submatrix_number)
        self.S = set()
        self.X_S = None
        self.correlation_row_norm1 = None
    
    def _Sweep_(self):
        """Compute the correlation between the atoms and the residuals"""
        self.correlation = np.abs(np.dot(self.A.T, self.residuals) / self.atom_norms)

    def _Update_Potential_Support_(self):
        """For each row of correlation submatrices, take the norm1 and add the argmax to the support"""
        # Store the current support size before this iteration
        previous_support = set(self.S)
        
        for i in range(self.submatrix_number):
            start_idx = i * self.submatrix_size
            end_idx = (i + 1) * self.submatrix_size if i != self.submatrix_number - 1 else self.num_vectors
            sub_correlation = self.correlation[:, start_idx:end_idx]
            sub_correlation_row_norm1 = np.linalg.norm(sub_correlation, ord=1, axis=1)
            # Zero out atoms already in support from PREVIOUS iterations only
            for j in previous_support:
                sub_correlation_row_norm1[j] = 0
            j = int(np.argmax(sub_correlation_row_norm1))
            self.S.add(j)
    
    def _Compute_Residuals_(self):
        self.A_s = self.A[:, list(self.S)]
        self.X_S = np.linalg.lstsq(self.A_s, self.B)[0]

    def _Update_Residuals_(self):
        self.A_s = self.A[:, list(self.S)]
        self.residuals = self.B - np.dot(self.A_s, self.X_S)

    def Run(self):
        ###While the norm of a column of residuals is not inferior to eps_0, continue the algorithm
        while (np.linalg.norm(self.residuals, axis=0).max() > self.eps_0) and (len(self.S) < self.support_size):
            self._Sweep_()
            self._Update_Potential_Support_()
            self._Compute_Residuals_()
            self._Update_Residuals_()
            ## Clean residuals that are below eps_0
            for i in range(self.residuals.shape[1]):
                ### If the norm of the residual is below eps_0, set it to zero
                if np.linalg.norm(self.residuals[:, i]) < self.eps_0:
                    self.residuals[:, i] = 0
            self.iterations += 1
        X = np.zeros((self.A.shape[1], self.B.shape[1]))
        X[list(self.S), :] = self.X_S
        return X
    ###anna's archive
    ###sci hub
    
    def Get_Support(self):
        """Get the selected support set"""
        return list(self.S)
    
    def Get_Iterations(self):
        """Get the number of iterations performed"""
        return self.iterations