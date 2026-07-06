"""DHS-SOM: Dynamic Hebbian Scheduling Self-Organizing Map.

Extends the standard Kohonen SOM with a decoupled update rule
(condition-based gating):

    dw_j(p) = alpha(p) * h_j(p) * (x - w_j)   if j in Lambda(p)   (competitive)
    dw_j(p) = phi(p)          * (x - w_j)     if j not in Lambda(p) (Hebbian pull)

with an epoch-dependent decay schedule for the auxiliary pulling
coefficient, under the constraint phi(p) << alpha(p):

    phi(p) = phi0 / (1 + gamma * p)

Early training (p -> 0): phi(p) drives rapid migration of dead neurons
back into the data distribution. Late training (p -> inf): phi(p) -> 0,
so the network reverts to pure competitive fine-tuning and avoids
oversmoothing.
"""

import numpy as np

from som import SOM


class DHSSOM(SOM):
    """SOM + Hebbian dynamic pulling for non-winning nodes.

    Extra parameters
    ----------------
    phi0  : initial pulling coefficient phi(0). Must satisfy phi0 << alpha0;
            the pull is applied once per *sample*, so keep it small
            (~1e-3 for a few hundred samples per epoch).
    gamma : decay constant of the scheduling function.
    """

    def __init__(self, *args, phi0=1e-3, gamma=1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.phi0 = phi0
        self.gamma = gamma

    def phi(self, p):
        """Auxiliary pulling coefficient schedule: phi0 / (1 + gamma * p)."""
        return self.phi0 / (1.0 + self.gamma * p)

    def _update(self, x, bmu_idx, p):
        sig = self.sigma(p)
        d2 = self.grid_dist2[bmu_idx]
        inside = d2 <= sig ** 2                          # Lambda_j(p) membership
        h = np.exp(-d2 / (2 * sig ** 2))
        # gating: competitive update inside Lambda, Hebbian pull outside
        coef = np.where(inside, self.alpha(p) * h, self.phi(p))
        self.weights += coef[:, None] * (x - self.weights)
