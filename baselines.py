"""Literature baselines for the dead-unit problem (NumPy re-implementations).

Four classic answers to "some units never win", written against the same
interface as `SOM` so that they run through the same experiments:

    ConscienceSOM  bias the competition by win frequency   (DeSieno 1988)
    FSCLSOM        scale the distortion by the win count    (Ahalt et al. 1990)
    NeuralGas      update every unit, weighted by its rank  (Martinetz et al. 1993)
    GNGU           grow the codebook, remove useless units  (Fritzke 1995, 1997)

These are re-implementations from the published descriptions, not ports of
reference code. Each docstring states the exact rule that is implemented
and where it was simplified to fit a fixed budget of `n_nodes` units and
the epoch-wise schedules of `SOM`.
"""

import numpy as np

from som import SOM


class ConscienceSOM(SOM):
    """Competitive learning with a conscience (after DeSieno 1988).

    Every unit keeps a running estimate p_j of how often it is the nearest
    unit, and the competition is biased against frequent winners:

        nearest = argmin_j ||x - w_j||^2
        p_j    <- p_j + beta * ([j == nearest] - p_j)
        winner  = argmin_j ||x - w_j||^2 - bias * (1/N - p_j)

    The *biased* winner is the one that learns (and, with sigma0 > 1, the
    center of the neighborhood). p_j follows the *unbiased* competition, so a
    starved unit keeps its advantage until it really is the nearest unit for
    some inputs. Units that win more than their fair share 1/N get a negative
    bias, which drives the codebook toward equiprobable use. (Some
    descriptions of the method update p_j with the biased winner instead;
    on this data the two variants behaved alike.)

    Extra parameters
    ----------------
    bias : bias factor C, in units of squared distance. bias / N is the
           largest head start a unit that never wins can get.
    beta : EMA coefficient B of the win frequency.
    """

    def __init__(self, *args, bias=10.0, beta=1e-4, **kwargs):
        super().__init__(*args, **kwargs)
        self.bias = bias
        self.beta = beta
        self.win_freq = np.full(self.n_nodes, 1.0 / self.n_nodes)

    def bmu(self, x):
        """Biased winner; also updates the win-frequency estimate."""
        d2 = ((self.weights - x) ** 2).sum(axis=1)
        self.win_freq *= 1.0 - self.beta
        self.win_freq[int(np.argmin(d2))] += self.beta
        return int(np.argmin(d2 - self.bias * (1.0 / self.n_nodes - self.win_freq)))


class FSCLSOM(SOM):
    """Frequency-sensitive competitive learning (after Ahalt et al. 1990).

    The distortion of each unit is multiplied by the number of times it has
    won so far:

        winner = argmin_j u_j * ||x - w_j||^2,      u_winner += 1

    with u_j = 1 initially. A unit that keeps winning becomes "more distant"
    for the purpose of the competition, so every unit eventually wins. There
    is no extra hyperparameter, and the counts are never forgotten.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.counts = np.ones(self.n_nodes)

    def bmu(self, x):
        """Count-scaled winner; also increments its count."""
        d2 = ((self.weights - x) ** 2).sum(axis=1)
        b = int(np.argmin(self.counts * d2))
        self.counts[b] += 1
        return b


class NeuralGas(SOM):
    """Neural gas (after Martinetz, Berkovich & Schulten 1993).

    There is no lattice: every unit is updated on every sample, weighted by
    its distance *rank* k_j (0 for the nearest unit):

        dw_j = alpha(p) * exp(-k_j / lambda(p)) * (x - w_j)

    with lambda decaying exponentially from `lam0` to `lam_end` over the
    epochs. Since every unit moves toward the data while lambda is large, no
    unit stays behind. For lambda -> 0 the rule becomes strict WTA.

    Simplification: alpha(p) is the epoch-wise schedule of `SOM` instead of
    a per-sample decay to a final value.

    Extra parameters
    ----------------
    lam0    : initial neighborhood range (default: n_nodes / 2)
    lam_end : range reached in the last epoch
    """

    def __init__(self, *args, lam0=None, lam_end=0.01, **kwargs):
        super().__init__(*args, **kwargs)
        self.lam0 = lam0 if lam0 is not None else self.n_nodes / 2
        self.lam_end = lam_end

    def lam(self, p):
        """Neighborhood range: exponential decay from lam0 to lam_end."""
        if self.epochs <= 1:
            return self.lam0
        return self.lam0 * (self.lam_end / self.lam0) ** (p / (self.epochs - 1))

    def _update(self, x, bmu_idx, p):
        d2 = ((self.weights - x) ** 2).sum(axis=1)
        rank = np.argsort(np.argsort(d2))                # 0 = nearest unit
        coef = self.alpha(p) * np.exp(-rank / self.lam(p))
        self.weights += coef[:, None] * (x - self.weights)


class GNGU(SOM):
    """Growing neural gas with utility, GNG-U (after Fritzke 1995, 1997),
    capped at `n_nodes` units.

    The network starts with two units placed on samples and grows. Per sample:

      1. find the nearest unit s1 and the second nearest s2;
      2. age all edges of s1; add ||x - w_s1||^2 to the error of s1 and
         ||x - w_s2||^2 - ||x - w_s1||^2 to its utility (how much the error
         would grow if s1 did not exist);
      3. move s1 by eps_b and its graph neighbors by eps_n toward x;
      4. connect s1 and s2 with a fresh edge; drop edges older than a_max
         and units left without edges;
      5. every `lam` samples: remove the unit with the smallest utility if
         (largest error) / (smallest utility) > k, then, if fewer than
         n_nodes units exist, insert a unit halfway between the unit with
         the largest error and its neighbor with the largest error;
      6. multiply all errors and utilities by `decay`.

    Removal by utility is what lets the network follow a changing
    distribution: units left behind in regions without data have (almost)
    zero utility and are re-inserted where the error is large.

    Simplifications: the size is capped at n_nodes instead of growing until
    a stopping criterion, and the utility check runs at insertion time
    (every `lam` samples), so at most one unit is relocated per `lam`
    samples. `init`, `alpha0` and `sigma0` are ignored; `weights` holds only
    the units that currently exist, so unused capacity counts as dead.

    Extra parameters
    ----------------
    eps_b, eps_n : step sizes of the winner and of its graph neighbors
    a_max        : maximum edge age
    lam          : samples between two insertions
    err_split    : factor applied to the errors of the two units a new unit
                   is inserted between
    decay        : per-sample decay factor of errors and utilities
    k            : utility threshold (smaller = removes units more readily)

    Defaults for eps_b, eps_n, a_max, lam, err_split and decay are the
    values of the simulations in Fritzke (1995).
    """

    def __init__(self, *args, eps_b=0.2, eps_n=0.006, a_max=50, lam=100,
                 err_split=0.5, decay=0.995, k=3.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eps_b = eps_b
        self.eps_n = eps_n
        self.a_max = a_max
        self.lam = max(int(round(lam)), 1)
        self.err_split = err_split
        self.decay = decay
        self.k = k
        self.step = 0

    # ------------------------------------------------------------------ setup

    def init_weights(self, X):
        """Start with two units on two distinct samples of X."""
        idx = self.rng.choice(len(X), size=2, replace=False)
        self.weights = X[idx].astype(float)
        self.initial_weights = self.weights.copy()
        self.age = np.full((2, 2), -1.0)     # -1: no edge, >= 0: age of the edge
        self.err = np.zeros(2)
        self.util = np.zeros(2)
        self.step = 0

    # ------------------------------------------------------------- structure

    def _keep(self, mask):
        """Drop all units where mask is False."""
        self.weights = self.weights[mask]
        self.age = self.age[np.ix_(mask, mask)]
        self.err = self.err[mask]
        self.util = self.util[mask]

    def _drop_isolated(self):
        connected = (self.age >= 0).any(axis=1)
        if not connected.all() and connected.sum() >= 2:
            self._keep(connected)

    def _remove_useless(self):
        if len(self.weights) <= 2:
            return
        i = int(np.argmin(self.util))
        if self.err.max() > self.k * self.util[i]:
            mask = np.ones(len(self.weights), dtype=bool)
            mask[i] = False
            self._keep(mask)
            self._drop_isolated()

    def _insert(self):
        n = len(self.weights)
        if n >= self.n_nodes:
            return
        q = int(np.argmax(self.err))
        nb = np.flatnonzero(self.age[q] >= 0)
        if nb.size == 0:
            return
        f = int(nb[np.argmax(self.err[nb])])
        self.weights = np.vstack([self.weights, 0.5 * (self.weights[q] + self.weights[f])])
        age = np.full((n + 1, n + 1), -1.0)
        age[:n, :n] = self.age
        age[q, f] = age[f, q] = -1.0                     # replace edge q-f ...
        age[q, n] = age[n, q] = age[f, n] = age[n, f] = 0.0   # ... by q-r, r-f
        self.age = age
        self.err[[q, f]] *= self.err_split
        self.err = np.append(self.err, self.err[q])
        self.util = np.append(self.util, 0.5 * (self.util[q] + self.util[f]))

    # --------------------------------------------------------------- training

    def train_epoch(self, X, p):
        """One pass over X in random order (the epoch index is not used:
        GNG-U has no schedules). Returns win counts by current unit index."""
        wins = np.zeros(self.n_nodes, dtype=int)
        for i in self.rng.permutation(len(X)):
            x = X[i]
            d2 = ((self.weights - x) ** 2).sum(axis=1)
            s1, s2 = np.argsort(d2)[:2]
            wins[s1] += 1
            nb = self.age[s1] >= 0
            self.age[s1, nb] += 1
            self.age[nb, s1] += 1
            self.err[s1] += d2[s1]
            self.util[s1] += d2[s2] - d2[s1]
            self.weights[s1] += self.eps_b * (x - self.weights[s1])
            self.weights[nb] += self.eps_n * (x - self.weights[nb])
            self.age[s1, s2] = self.age[s2, s1] = 0.0
            old = self.age[s1] > self.a_max
            if old.any():
                self.age[s1, old] = -1.0
                self.age[old, s1] = -1.0
                self._drop_isolated()
            self.step += 1
            if self.step % self.lam == 0:
                self._remove_useless()
                self._insert()
            self.err *= self.decay
            self.util *= self.decay
        return wins


if __name__ == "__main__":
    from som import make_color_data

    X = make_color_data()
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")
    common = dict(grid_h=6, grid_w=6, dim=3, sigma0=0.8, epochs=30, seed=42)
    for name, cls, extra in [
        ("conscience / far init", ConscienceSOM, dict(init="far", far_ratio=0.3)),
        ("FSCL / far init", FSCLSOM, dict(init="far", far_ratio=0.3)),
        ("neural gas / far init", NeuralGas, dict(init="far", far_ratio=0.3)),
        ("GNG-U", GNGU, {}),
    ]:
        model = cls(**common, **extra).fit(X, verbose=False)
        print(f"[{name}] final QE {model.quantization_error(X):.4f} | "
              f"dead {model.dead_neuron_ratio(X):.1%}")
