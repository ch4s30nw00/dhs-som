"""Standard Kohonen Self-Organizing Map (NumPy baseline).

Baseline model for the DHS-SOM project. Implements the classic
winner-takes-all (WTA) competitive learning rule:

    dw_j(p) = alpha(p) * h_j(p) * (x - w_j)   if j in neighborhood(BMU)
    dw_j(p) = 0                                otherwise

Nodes that never win (and never fall inside a winner's neighborhood)
receive no updates -> the "dead neurons" problem this project targets.
"""

import numpy as np


class SOM:
    """Standard Kohonen SOM on a 2-D rectangular grid.

    Parameters
    ----------
    grid_h, grid_w : lattice size (grid_h * grid_w nodes)
    dim            : input dimensionality D
    alpha0         : initial learning rate alpha(0)
    sigma0         : initial neighborhood radius (default: half of max grid side)
    epochs         : number of training epochs
    init           : "random"   - uniform over the data range
                     "far"      - `far_ratio` of nodes placed far outside the
                                  data range to deliberately induce dead neurons
                     "forgy"    - n_nodes distinct samples drawn from the data
                                  (Forgy 1965), so every node starts on data
                     "kmeans++" - D^2-weighted seeding (Arthur & Vassilvitskii
                                  2007): samples spread out over the data
    far_ratio      : fraction of nodes mis-initialized when init="far"
    seed           : RNG seed (share it between models for fair comparison)
    """

    def __init__(self, grid_h, grid_w, dim, alpha0=0.5, sigma0=None,
                 epochs=30, init="random", far_ratio=0.15, seed=0):
        self.grid_h = grid_h
        self.grid_w = grid_w
        self.n_nodes = grid_h * grid_w
        self.dim = dim
        self.alpha0 = alpha0
        self.sigma0 = sigma0 if sigma0 is not None else max(grid_h, grid_w) / 2
        self.epochs = epochs
        self.init = init
        self.far_ratio = far_ratio
        self.rng = np.random.default_rng(seed)

        # grid coordinates of each node, shape (n_nodes, 2)
        yy, xx = np.meshgrid(np.arange(grid_h), np.arange(grid_w), indexing="ij")
        self.grid_pos = np.column_stack([yy.ravel(), xx.ravel()]).astype(float)
        # pairwise squared grid distances, shape (n_nodes, n_nodes)
        diff = self.grid_pos[:, None, :] - self.grid_pos[None, :, :]
        self.grid_dist2 = (diff ** 2).sum(-1)

        self.weights = None          # (n_nodes, dim), set by init_weights()
        self.history = {"qe": [], "dead_ratio": [], "win_counts": None}

    # ------------------------------------------------------------------ setup

    def init_weights(self, X):
        """Set the initial weights from the data X available at start-up.

        "random"/"far" only use the range of X; "forgy"/"kmeans++" place
        nodes on actual samples of X.
        """
        if self.init in ("random", "far"):
            lo, hi = X.min(axis=0), X.max(axis=0)
            w = self.rng.uniform(lo, hi, size=(self.n_nodes, self.dim))
            if self.init == "far":
                n_far = int(self.n_nodes * self.far_ratio)
                far_idx = self.rng.choice(self.n_nodes, size=n_far, replace=False)
                # place mis-initialized nodes well outside the data distribution
                span = hi - lo
                w[far_idx] = self.rng.uniform(hi + 1.5 * span, hi + 2.5 * span,
                                              size=(n_far, self.dim))
        elif self.init == "forgy":
            w = self._init_forgy(X)
        elif self.init == "kmeans++":
            w = self._init_kmeanspp(X)
        else:
            raise ValueError(f"unknown init: {self.init!r}")
        self.weights = w
        self.initial_weights = w.copy()

    def _init_forgy(self, X):
        """Forgy initialization: n_nodes samples drawn without replacement."""
        if len(X) < self.n_nodes:
            raise ValueError(f"forgy init needs at least {self.n_nodes} samples, "
                             f"got {len(X)}")
        idx = self.rng.choice(len(X), size=self.n_nodes, replace=False)
        return X[idx].astype(float)

    def _init_kmeanspp(self, X):
        """k-means++ seeding: each new node is a sample drawn with probability
        proportional to its squared distance to the nearest node chosen so far."""
        n = len(X)
        w = np.empty((self.n_nodes, self.dim))
        w[0] = X[self.rng.integers(n)]
        d2 = ((X - w[0]) ** 2).sum(axis=1)
        for j in range(1, self.n_nodes):
            total = d2.sum()
            # all samples already covered (duplicates): fall back to uniform
            prob = d2 / total if total > 0 else np.full(n, 1.0 / n)
            w[j] = X[self.rng.choice(n, p=prob)]
            d2 = np.minimum(d2, ((X - w[j]) ** 2).sum(axis=1))
        return w

    # -------------------------------------------------------------- schedules

    def alpha(self, p):
        """Learning rate decay: exponential over epochs."""
        return self.alpha0 * np.exp(-p / self.epochs)

    def sigma(self, p):
        """Neighborhood radius decay: exponential, reaching 1.0 at the last epoch."""
        if self.sigma0 <= 1.0:
            return self.sigma0
        tau = self.epochs / np.log(self.sigma0)
        return max(self.sigma0 * np.exp(-p / tau), 1.0)

    # --------------------------------------------------------------- training

    def bmu(self, x):
        """Index of the best-matching unit for a single sample."""
        d2 = ((self.weights - x) ** 2).sum(axis=1)
        return int(np.argmin(d2))

    def _update(self, x, bmu_idx, p):
        """One weight update. Overridden by DHS-SOM for outside-Lambda nodes."""
        sig = self.sigma(p)
        d2 = self.grid_dist2[bmu_idx]                    # (n_nodes,)
        inside = d2 <= sig ** 2                          # Lambda_j(p) membership
        h = np.exp(-d2 / (2 * sig ** 2))                 # Gaussian neighborhood
        coef = np.where(inside, self.alpha(p) * h, 0.0)  # outside: dw = 0
        self.weights += coef[:, None] * (x - self.weights)

    def train_epoch(self, X, p):
        """One pass over X in random order at epoch index p.

        Returns the per-node win counts of this pass. Exposed separately from
        fit() so that experiments can feed different data at each epoch
        (streaming, distribution shift).
        """
        order = self.rng.permutation(len(X))
        wins = np.zeros(self.n_nodes, dtype=int)
        for i in order:
            b = self.bmu(X[i])
            wins[b] += 1
            self._update(X[i], b, p)
        return wins

    def fit(self, X, verbose=True):
        if self.weights is None:
            self.init_weights(X)
        for p in range(self.epochs):
            wins = self.train_epoch(X, p)
            qe = self.quantization_error(X)
            dead = float((wins == 0).mean())
            self.history["qe"].append(qe)
            self.history["dead_ratio"].append(dead)
            self.history["win_counts"] = wins
            if verbose and (p % 5 == 0 or p == self.epochs - 1):
                print(f"  epoch {p:3d} | QE {qe:.4f} | dead {dead:.1%}")
        return self

    # ---------------------------------------------------------------- metrics

    def quantization_error(self, X):
        """Mean distance from each sample to its BMU."""
        d2 = ((X[:, None, :] - self.weights[None, :, :]) ** 2).sum(-1)
        return float(np.sqrt(d2.min(axis=1)).mean())

    def win_counts(self, X):
        """How many samples map to each node (final mapping)."""
        d2 = ((X[:, None, :] - self.weights[None, :, :]) ** 2).sum(-1)
        return np.bincount(d2.argmin(axis=1), minlength=self.n_nodes)

    def dead_neuron_ratio(self, X):
        return float((self.win_counts(X) == 0).mean())

    def topographic_error(self, X):
        """Fraction of samples whose best and second-best matching units are
        not adjacent on the lattice (Kiviluoto 1996). Diagonal neighbors
        count as adjacent. Only meaningful when a lattice neighborhood is
        used during training (sigma0 > 1)."""
        d2 = ((X[:, None, :] - self.weights[None, :, :]) ** 2).sum(-1)
        two = np.argpartition(d2, 1, axis=1)[:, :2]
        return float((self.grid_dist2[two[:, 0], two[:, 1]] > 2).mean())


# ---------------------------------------------------------------------- demo

# the eight color clusters of the demo dataset (also used by scenarios.py)
COLOR_BASE = np.array([
    [1.0, 0.0, 0.0],  # red
    [0.0, 1.0, 0.0],  # green
    [0.0, 0.0, 1.0],  # blue
    [1.0, 1.0, 0.0],  # yellow
    [0.0, 1.0, 1.0],  # cyan
    [1.0, 0.0, 1.0],  # magenta
    [0.2, 0.2, 0.2],  # dark gray
    [0.9, 0.9, 0.9],  # near white
])
COLOR_NAMES = ["red", "green", "blue", "yellow", "cyan", "magenta",
               "dark gray", "near white"]


def make_color_data(n_per_cluster=80, noise=0.05, seed=0):
    """Classic SOM demo dataset: noisy RGB color clusters in [0, 1]^3."""
    rng = np.random.default_rng(seed)
    X = np.vstack([c + rng.normal(0, noise, size=(n_per_cluster, 3))
                   for c in COLOR_BASE])
    return np.clip(X, 0.0, 1.0)


def plot_som(som, X, path="som_result.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    h, w = som.grid_h, som.grid_w
    axes[0].imshow(np.clip(som.initial_weights.reshape(h, w, -1), 0, 1))
    axes[0].set_title("Initial weights")
    axes[1].imshow(np.clip(som.weights.reshape(h, w, -1), 0, 1))
    axes[1].set_title("Trained weights")
    wins = som.win_counts(X).reshape(h, w)
    im = axes[2].imshow(wins, cmap="viridis")
    axes[2].set_title(f"Win counts (dead: {(wins == 0).sum()} nodes)")
    fig.colorbar(im, ax=axes[2], shrink=0.8)
    for ax in axes:
        ax.set_xticks([]), ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved -> {path}")


if __name__ == "__main__":
    X = make_color_data()
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")

    print("[standard SOM / random init]")
    som = SOM(grid_h=10, grid_w=10, dim=3, epochs=30, init="random", seed=42)
    som.fit(X)
    print(f"  final QE {som.quantization_error(X):.4f} | "
          f"dead neurons {som.dead_neuron_ratio(X):.1%}")
    plot_som(som, X, "som_result.png")

    print("[standard SOM / far init  (dead-neuron scenario)]")
    som_far = SOM(grid_h=10, grid_w=10, dim=3, epochs=30, init="far", seed=42)
    som_far.fit(X)
    print(f"  final QE {som_far.quantization_error(X):.4f} | "
          f"dead neurons {som_far.dead_neuron_ratio(X):.1%}")
    plot_som(som_far, X, "som_far_init.png")
