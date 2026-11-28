import numpy as np

class OMPMMV:
    """THE OMMP class will be used to reduce the size of A in case we have many vectors with close similarity in support
    The simple OMP algorithm will thenn be applied on the vectors individually with this reduced A."""
    def __init__(self,A,B,eps_0,support_size):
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
        self.S = []
        self.X_S = None
        self.correlation_row_norm1 = None
        self.k = 0
        self.j = None
        self.Q = None
        self.R = None
        self.q = None
        self.residual_energy = np.sum(self.B**2, axis=0)
    
    def _Sweep_(self):
        """Compute or update correlations using QR updates only."""
        if self.k == 0:
            self.correlation = np.dot(self.A.T, self.B) / self.atom_norms
        else:
            qTB = np.dot(self.q.T, self.B)
            qA = np.dot(self.A.T, self.q) / self.atom_norms
            self.correlation = self.correlation - np.dot(qA, qTB)

    def _Update_Potential_Support_(self):
        """For each row of correlation, take the norm1 and add the argmax to the support"""
        self.correlation_row_norm1 = np.linalg.norm(np.abs(self.correlation), ord=1, axis=1)
        for i in self.S:
            self.correlation_row_norm1[i] = 0
        self.j = int(np.argmax(self.correlation_row_norm1))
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
            norm = np.sqrt(max(norm_phi**2 - np.linalg.norm(w)**2, 0.0))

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
        """Update residual energy from the latest QR vector."""
        qTB = np.dot(self.q.T, self.B).reshape(-1)
        self.residual_energy = np.maximum(self.residual_energy - qTB * qTB, 0.0)

    def _Compute_Solution_(self):
        """Compute coefficients once at the end (QR1 philosophy)."""
        self.A_s = self.A[:, self.S]
        y = np.dot(self.Q.T, self.B)
        self.X_S = np.linalg.solve(self.R, y)

    def Run(self):
        ###While the norm of a column of residuals is not inferior to eps_0, continue the algorithm
        while (np.sqrt(self.residual_energy).max() > self.eps_0) and (len(self.S) < self.support_size):
            self._Sweep_()
            self._Update_Potential_Support_()
            self._Update_QR_()
            self._Update_Residual_()
            self.k += 1
            self.iterations += 1
        if len(self.S) > 0:
            self._Compute_Solution_()
        else:
            self.X_S = np.zeros((0, self.B.shape[1]))
        X = np.zeros((self.A.shape[1], self.B.shape[1]))
        X[list(self.S), :] = self.X_S
        return X
    
    def Get_Support(self):
        """Get the selected support set"""
        return list(self.S)
    
    def Get_Iterations(self):
        """Get the number of iterations performed"""
        return self.iterations