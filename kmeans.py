"""Batch k-means (Lloyd's algorithm) baseline (NumPy).

In the strict-WTA regime used by the experiments (sigma0 < 1, only the
winner is updated) the standard SOM update reduces to

    w_bmu += alpha(p) * (x - w_bmu)

which is online (MacQueen-style) k-means with k = number of nodes and a
decaying step size. A "dead neuron" is then exactly an "empty cluster".
Batch k-means is therefore the natural reference point: same objective
(quantization error), same k, but full-batch centroid updates instead of
per-sample steps.

Empty clusters are deliberately *not* re-seeded: a centroid that owns no
sample keeps its position and is counted as dead, so the dead ratio is
directly comparable with the SOM models.
"""

import numpy as np

from som import SOM


class BatchKMeans(SOM):
    """Lloyd's k-means with k = grid_h * grid_w centroids.

    Subclasses `SOM` only to share initialization (`init`, `far_ratio`,
    `seed`), metrics and the `fit` / `train_epoch` interface. The lattice
    plays no role; `alpha0` and `sigma0` are ignored. One "epoch" is one
    Lloyd iteration (assignment step + centroid update) on the data passed
    to `train_epoch`.
    """

    def train_epoch(self, X, p):
        """One Lloyd iteration on X. Returns the cluster sizes (win counts)
        of the assignment step; empty clusters are left where they are."""
        d2 = ((X[:, None, :] - self.weights[None, :, :]) ** 2).sum(-1)
        assign = d2.argmin(axis=1)
        wins = np.bincount(assign, minlength=self.n_nodes)
        sums = np.zeros_like(self.weights)
        np.add.at(sums, assign, X)
        alive = wins > 0
        self.weights[alive] = sums[alive] / wins[alive, None]
        return wins


if __name__ == "__main__":
    from som import make_color_data

    X = make_color_data()
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")
    for init in ("random", "forgy", "kmeans++"):
        print(f"[batch k-means / {init} init]")
        km = BatchKMeans(grid_h=6, grid_w=6, dim=3, epochs=30, init=init, seed=42)
        km.fit(X)
        print(f"  final QE {km.quantization_error(X):.4f} | "
              f"dead {km.dead_neuron_ratio(X):.1%}")
