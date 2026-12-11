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


class AdaptiveDHSSOM(SOM):
    """SOM + win-frequency-gated pull applied to starved nodes only.

    `DHSSOM` pulls *every* node outside Lambda (including healthy ones) on
    every sample, and switches the pull off by an epoch schedule. This
    variant replaces the epoch schedule with a per-node, state-dependent
    gate:

        f_j <- (1 - beta) * f_j + beta * [j == BMU]     (win-frequency EMA)
        j is "starved"  iff  f_j < theta / n_nodes

    and only starved nodes outside Lambda receive the auxiliary pull

        dw_j = phi * (x - w_j)

    The competitive branch (BMU search and the update inside Lambda) is
    exactly the standard SOM, so nodes that already carry quantization load
    are never touched by the pull, and the pull never switches off: a node
    that starts starving late in training (e.g. after a distribution shift)
    is picked up again.

    pull="nearest" (default): per sample, only the starved node closest to x
        is pulled, i.e. the starved nodes run their own winner-takes-all
        competition for the sample. This breaks the symmetry between starved
        nodes, so they spread over different regions of the data.
    pull="all": every starved node is pulled toward every sample. All starved
        nodes then contract toward the same running mean of the data and
        onto each other; kept as an ablation of the literal "gate the DHS
        pull by win frequency" idea.

    Relation to DeSieno (1988) conscience learning
    ----------------------------------------------
    Conscience learning keeps the same statistic (an EMA p_j of each node's
    win frequency) but uses it as a *bias on the competition*: the winner is
    argmin_j ||x - w_j||^2 - C * (1/N - p_j), so frequent winners are
    handicapped, starved nodes eventually win samples that are not nearest
    to them, and the codebook is driven toward equiprobable use. Here the
    statistic is used only as a *binary gate on the auxiliary branch*:

      - the true nearest node always wins and takes the competitive update,
        so healthy nodes are neither handicapped nor moved by the pull;
      - only a floor on usage (theta / N) is enforced instead of
        equiprobability, a one-sided conscience;
      - no bias constant C in squared-distance units has to be tuned, since
        the threshold is relative to the fair share 1/N.

    With pull="nearest" and phi = 1 the starved node jumps onto the current
    sample, which is the online re-seeding of dead codebook entries with
    data points used in vector quantization.

    Extra parameters
    ----------------
    phi   : pull coefficient for starved nodes, constant over epochs
            (0 < phi <= 1). It does not need phi << alpha as in `DHSSOM`:
            it moves nodes that carry (almost) no quantization load, and
            with pull="nearest" only one of them per sample. Default 0.5,
            the scale of alpha0.
    beta  : EMA coefficient of the win frequency. Default 1 / (5 * n_nodes):
            a window of 5 * n_nodes samples, in which a node with the fair
            share 1/N is expected to win about 5 times.
    theta : starvation threshold as a fraction of the fair share 1/N.
            Starting from the fair share, a node is flagged after
            ln(1 / theta) / beta samples without a win; with the defaults
            that is about 11.5 * n_nodes samples, and a node that really
            holds a fair share is flagged with probability ~ exp(-11.5).
    pull  : "nearest" or "all" (see above).
    """

    def __init__(self, *args, phi=0.5, beta=None, theta=0.1, pull="nearest",
                 **kwargs):
        super().__init__(*args, **kwargs)
        if pull not in ("nearest", "all"):
            raise ValueError(f"unknown pull mode: {pull!r}")
        self.phi = phi
        self.beta = beta if beta is not None else 1.0 / (5 * self.n_nodes)
        self.theta = theta
        self.pull = pull
        # start every node at the fair share: nobody is starved before it
        # has had ln(1 / theta) / beta samples to win something
        self.win_freq = np.full(self.n_nodes, 1.0 / self.n_nodes)

    def starved(self):
        """Boolean mask of nodes whose win frequency is below the threshold."""
        return self.win_freq < self.theta / self.n_nodes

    def _update(self, x, bmu_idx, p):
        sig = self.sigma(p)
        d2 = self.grid_dist2[bmu_idx]
        inside = d2 <= sig ** 2                          # Lambda_j(p) membership
        h = np.exp(-d2 / (2 * sig ** 2))
        coef = np.where(inside, self.alpha(p) * h, 0.0)  # standard SOM branch
        # gating: pull only starved nodes outside Lambda
        cand = np.flatnonzero(self.starved() & ~inside)
        if cand.size:
            if self.pull == "all":
                coef[cand] = self.phi
            else:
                near = ((self.weights[cand] - x) ** 2).sum(axis=1).argmin()
                coef[cand[near]] = self.phi
        self.weights += coef[:, None] * (x - self.weights)
        # win-frequency EMA
        self.win_freq *= 1.0 - self.beta
        self.win_freq[bmu_idx] += self.beta
