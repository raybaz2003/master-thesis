import numpy as np


class OMMP:
    """OMMP using incremental QR updates and one final solve."""

    def __init__(self, A, B, eps_0, support_size):
        self.A = A
        self.B = B
        self.eps_0 = eps_0
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1, 1)
        self.support_size = support_size
        self.correlation = None
        self.A_s = None
        self.iterations = 0
        self.residuals = B
        self.num_vectors = B.shape[1]
        self.num_of_atoms = A.shape[1]

        self.S = []
        self._support_mask = np.zeros(self.num_of_atoms, dtype=bool)
        self.X_S = None

        # QR state of A[:, S]
        self.k = 0
        self.Q = None
        self.R = None
        self.q = None

        # Keep one residual-energy per vector; stopping uses max column norm.
        self.residual_energy = np.sum(self.B ** 2, axis=0)

    def _Sweep_(self):
        """Compute correlations from the current residual after all QR updates."""
        if self.k == 0:
            self.residuals = self.B
        else:
            self.residuals = self.B - np.dot(self.Q, np.dot(self.Q.T, self.B))

        # Match non-QR behavior: solved vectors stop contributing to selection.
        col_norms = np.linalg.norm(self.residuals, axis=0)
        solved = col_norms < self.eps_0
        if np.any(solved):
            self.residuals[:, solved] = 0.0

        self.correlation = np.dot(self.A.T, self.residuals) / self.atom_norms

    def _Select_New_Atoms_(self):
        """Select one best atom per vector (OMMP style), deduplicated and unselected only."""
        selected = []
        corr_abs = np.abs(self.correlation)

        for i in range(self.num_vectors):
            col = corr_abs[:, i].copy()
            col[self._support_mask] = 0.0
            j = int(np.argmax(col))
            if col[j] > 0.0 and (not self._support_mask[j]):
                selected.append(j)

        # Keep insertion order, remove duplicates.
        unique_selected = list(dict.fromkeys(selected))
        return unique_selected

    def _Update_QR_Batch_(self, atom_indices):
        """Add multiple atoms at once via k-rank QR update. All atoms accepted without rejection."""
        if len(atom_indices) == 0:
            return
        
        for j in atom_indices:
            phi = self.A[:, j].reshape(-1, 1)
            norm_phi = np.linalg.norm(phi)

            if self.k == 0:
                self.q = phi / norm_phi
                self.Q = self.q
                self.R = np.array([[norm_phi]])
                self.S.append(j)
                self._support_mask[j] = True
                self.k += 1
            else:
                w = np.dot(self.Q.T, phi)
                v = phi - np.dot(self.Q, w)
                norm = np.sqrt(max(norm_phi ** 2 - np.linalg.norm(w) ** 2, 0.0))

                self.q = v / norm
                self.Q = np.concatenate((self.Q, self.q), axis=1)

                R_new = np.zeros((self.k + 1, self.k + 1))
                R_new[:self.k, :self.k] = self.R
                R_new[:self.k, self.k] = w.flatten()
                R_new[self.k, self.k] = norm
                self.R = R_new

                self.S.append(j)
                self._support_mask[j] = True
                self.k += 1

    def _Update_Residual_Energy_Batch_(self):
        """Update residual energy once after all atoms in batch have been added."""
        # Compute residual energy as ||B - Q Q^T B||_2^2 for each column
        if self.k == 0:
            self.residual_energy = np.sum(self.B ** 2, axis=0)
        else:
            QTB = np.dot(self.Q.T, self.B)
            self.residual_energy = np.maximum(np.sum(self.B ** 2, axis=0) - np.sum(QTB ** 2, axis=0), 0.0)

    def _Compute_Solution_(self):
        """Compute coefficients once at the end."""
        self.A_s = self.A[:, self.S]
        y = np.dot(self.Q.T, self.B)
        self.X_S = np.linalg.solve(self.R, y)

    def Run(self):
        """Run OMMP with k-rank batch QR updates until residual threshold or support cap is reached."""
        while (np.sqrt(self.residual_energy).max() > self.eps_0) and (len(self.S) < self.support_size):
            self._Sweep_()
            new_atoms = self._Select_New_Atoms_()
            if len(new_atoms) == 0:
                break

            # Add all atoms in one batch, then update residual energy once
            self._Update_QR_Batch_(new_atoms)
            self._Update_Residual_Energy_Batch_()

            self.iterations += 1

        if len(self.S) > 0:
            self._Compute_Solution_()
        else:
            self.X_S = np.zeros((0, self.B.shape[1]))

        X = np.zeros((self.A.shape[1], self.B.shape[1]))
        if len(self.S) > 0:
            X[self.S, :] = self.X_S
        return X

    def Get_Support(self):
        """Get the selected support set."""
        return list(self.S)

    def Get_Iterations(self):
        """Get the number of iterations performed."""
        return self.iterations


def ommp_qr_python(A, B, epsilon=1e-6, support_size=None):
    """Functional wrapper for QR-based OMMP."""
    if support_size is None:
        support_size = min(A.shape)

    ommp = OMMP(A, B, epsilon, support_size)
    X = ommp.Run()
    support = np.array(ommp.Get_Support(), dtype=np.int32)
    k = ommp.Get_Iterations()
    return X, support, k
