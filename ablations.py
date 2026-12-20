"""Ablation models for one question: why does neural gas do well on data
where hardly any unit dies? (NumPy; used by part N of the experiments.)

Neural gas differs from winner-takes-all learning in two ways at once: the
competition is *soft* (every unit moves, weighted by its distance rank), and
the softness is *annealed* (a wide range early, a narrow one late). The two
classes below take the rule apart:

    ConstantRankSOM   the rank-based update with a constant range: soft
                      competition without annealing
    NeuralGasReseed   neural gas plus the win-frequency gate of
                      `AdaptiveDHSSOM`: soft competition and re-seeding of
                      starved units

Neither is a method from the literature; each isolates one ingredient.
The remaining ablations (neural gas with a hard end, with another
initialization, a lattice with a constant radius) need no new class and are
defined in scenarios.py.
"""

import numpy as np

from baselines import NeuralGas


class ConstantRankSOM(NeuralGas):
    """Neural gas without annealing.

        dw_j = alpha(p) * exp(-k_j / lam_c) * (x - w_j)

    with the same range `lam_c` in every epoch (k_j is the distance rank of
    unit j, 0 for the nearest). lam_c -> 0 is strict WTA; at lam_c = 1 the
    second nearest unit takes 37% of the winner's step, the third 14%.

    Extra parameter
    ---------------
    lam_c : range of the rank neighborhood, constant over the epochs
    """

    def __init__(self, *args, lam_c=1.0, **kwargs):
        super().__init__(*args, lam0=lam_c, lam_end=lam_c, **kwargs)
        self.lam_c = lam_c


class NeuralGasReseed(NeuralGas):
    """Neural gas with re-seeding of starved units.

    The neural gas update is unchanged. On top of it every unit keeps the
    win-frequency estimate of `AdaptiveDHSSOM` (an EMA of how often it is
    the nearest unit), and per sample the starved unit closest to x, if
    there is one, is pulled with coefficient `phi` instead of its rank
    coefficient (whichever is larger):

        starved_j = f_j < theta / N
        dw_s = max(phi, alpha(p) * exp(-k_s / lambda(p))) * (x - w_s)

    for s = the starved unit nearest to x. This is `AdaptiveDHSSOM` with
    pull="nearest", with the rank neighborhood in place of the lattice.

    Extra parameters (as in `AdaptiveDHSSOM`)
    -----------------------------------------
    phi   : pull coefficient for the selected starved unit
    beta  : EMA coefficient of the win frequency (default 1 / (5 * n_nodes))
    theta : starvation threshold as a fraction of the fair share 1 / N
    """

    def __init__(self, *args, phi=0.5, beta=None, theta=0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.phi = phi
        self.beta = beta if beta is not None else 1.0 / (5 * self.n_nodes)
        self.theta = theta
        self.win_freq = np.full(self.n_nodes, 1.0 / self.n_nodes)

    def starved(self):
        """Boolean mask of units whose win frequency is below the threshold."""
        return self.win_freq < self.theta / self.n_nodes

    def _update(self, x, bmu_idx, p):
        d2 = ((self.weights - x) ** 2).sum(axis=1)
        rank = np.argsort(np.argsort(d2))                # 0 = nearest unit
        coef = self.alpha(p) * np.exp(-rank / self.lam(p))
        cand = np.flatnonzero(self.starved())
        cand = cand[cand != bmu_idx]
        if cand.size:
            s = cand[d2[cand].argmin()]
            coef[s] = max(coef[s], self.phi)
        self.weights += coef[:, None] * (x - self.weights)
        # win-frequency EMA
        self.win_freq *= 1.0 - self.beta
        self.win_freq[bmu_idx] += self.beta


if __name__ == "__main__":
    from som import make_color_data

    X = make_color_data()
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")
    common = dict(grid_h=6, grid_w=6, dim=3, epochs=30, init="far",
                  far_ratio=0.3, seed=42)
    for name, cls, extra in [
        ("constant rank range 1 / far init", ConstantRankSOM, dict(lam_c=1.0)),
        ("neural gas + re-seeding / far init", NeuralGasReseed, {}),
    ]:
        model = cls(**common, **extra).fit(X, verbose=False)
        print(f"[{name}] final QE {model.quantization_error(X):.4f} | "
              f"dead {model.dead_neuron_ratio(X):.1%}")
