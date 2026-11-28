import numpy as np

class OMP_MIL:
    """OMP using the matrix inversion lemma (MIL) to update the solution.

    A biorthogonal basis Psi of the selected atoms is updated at every iteration, so the
    least-squares solution, the residual energy and the correlations are all updated
    incrementally. Correlations are kept un-normalised (A^T r) for the update formulas
    and divided by the atom norms only when selecting the next atom."""
    def __init__(self,A,b,eps_0,support_size):
        self.A = A
        self.b = b
        self.eps_0_squared = eps_0**2
        self.support_size = support_size
        self.r_energy = np.dot(self.b.T,self.b).item()
        self.A_S = []
        self.atom_norms = np.linalg.norm(self.A, axis=0).reshape(-1,1)
        # Un-normalised inner products: I_0 = A^T u and the Gram matrix A^T A
        self.initial_correlation = np.dot(self.A.T,self.b)
        self.grammian = np.dot(self.A.T,self.A)
        self.correlation = self.initial_correlation.copy()
        self.Lambda = 0
        self.BB = None
        self.h = None
        self.j = None
        self.k = 0
        self.delta = 0
        self.x_s = 0
        self.S = []
        self.shape = A.shape
    
    def _Update_Support_(self):
        """Update the support set with the index of the atom with the highest normalised correlation"""
        scores = np.abs(self.correlation) / self.atom_norms
        scores[self.S] = 0  # never select an atom twice
        self.j = int(np.argmax(scores))
        self.S.append(self.j)

    def _Update_Biorthogonal_Basis_(self):
        phi = self.A[:,self.j].reshape(-1,1)
        if (self.k == 0):
            # Ψ(k) = Φ(k) . (Φ(k)^T . Φ(k))^(-1)
            temp = np.dot(phi.T,phi)
            inv = 1.0 / np.asarray(temp).item()
            self.BB = inv * phi
        else:
            # h = Ψ(k-1)^T .  phi(nk)
            self.h = np.dot(self.BB.T,phi)
            # λ^(-1) = ||phi(nk)||^2 - ||Φ(k-1) . h||
            temp = np.dot(self.A_S,self.h)
            reverse_lambda = np.dot(phi.T,phi) - np.dot(temp.T,temp)
            self.Lambda = 1.0 / reverse_lambda.item()
            # λ*v = λ*(phi(nk) - Φ(k-1) . h)
            v_normalised = self.Lambda*(phi - temp)
            # Ψ(k) = [Ψ(k-1) - (λ*v) . h^T | λ*v]
            self.BB = self.BB - np.dot(v_normalised,self.h.T)
            self.BB = np.hstack([self.BB,v_normalised])
            # Δ = λ * (I_0(nk) - h^T . I_0(n1,n2,...,nk-1))
            previous_S = self.S[:-1]
            self.delta = self.Lambda * (self.initial_correlation[self.j,0] - np.dot(self.h.T,self.initial_correlation[previous_S,0]))
            self.delta = self.delta.item()
        self.A_S = self.A[:,self.S]


    def _Update_Provisional_Solution_(self):
        """Update the provisional solution x_s using least squares on the selected atoms"""
        # x(k) = Ψ(k).T . u
        self.x_s = np.dot(self.BB.T,self.b)


    def _Update_Residual_(self):
        """Update the residual r"""
        if self.k == 0:
            # ||r(k)||^2 = ||u - Φ(k) . x(k)||^2
            self._Update_Provisional_Solution_()
            r = self.b - np.dot(self.A_S,self.x_s)
            self.r_energy = np.dot(r.T,r).item()
        else:
            # ||r(k)||^2 = ||r(k-1)||^2 + Δ^2 / λ - 2 * Δ * I_k-1(nk)
            self.r_energy = self.r_energy + self.delta**2 / self.Lambda - 2 * self.delta * self.correlation[self.j,0]
        
    def _Sweep_(self):
        """Compute correlations between atoms and residual"""
        if self.k==0:
            # I(k) = Φ^T . r(k)
            r = self.b - np.dot(self.A_S,self.x_s)
            self.correlation = np.dot(self.A.T,r)
        else:
            # I(k) = I(k-1) - Δ * Γ_nk + Δ * Γ(n1,n2,...,nk-1) . h
            previous_S = self.S[:-1]
            temp = self.delta * np.dot(self.grammian[:,previous_S],self.h)
            self.correlation = self.correlation - self.delta * self.grammian[:,self.j].reshape(-1,1) + temp

    def Run(self):
        """Run the OMP algorithm until the stopping criterion is met"""
        while (self.r_energy > self.eps_0_squared and self.k < self.support_size):
            self._Update_Support_()
            self._Update_Biorthogonal_Basis_()
            self._Update_Residual_()
            self._Sweep_()
            self.k += 1
        self._Update_Provisional_Solution_()
        x = np.zeros((self.shape[1],1))
        x[self.S] = self.x_s
        return x
    
    def Get_Support(self):
        """Get the selected support set"""
        return self.S
    
    def Get_Iteration(self):
        """Get the number of iterations performed"""
        return self.k