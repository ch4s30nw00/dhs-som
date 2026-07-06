"""Comparison experiment: standard SOM vs DHS-SOM.

Dead-neuron scenario (matches the paper's Figure 1 setting):
  - 30% of nodes are mis-initialized far outside the data distribution
    (init="far"),
  - strict WTA regime (sigma0=0.8 -> only the winner is updated), the
    classic setting of DeSieno (1988) / Ahalt et al. (1990): with wider
    neighborhoods, far nodes get rescued for free through their lattice
    neighbors, so the pathology never manifests.

Both models share the same seed -> identical initial weights and identical
sample presentation order, so any difference comes from the update rule only.

Reported metrics:
  QE   - quantization error (mean distance sample -> BMU)
  dead - fraction of nodes that are never a BMU for any sample
"""

import numpy as np

from som import SOM, make_color_data
from dhs_som import DHSSOM

GRID = dict(grid_h=6, grid_w=6, dim=3)
TRAIN = dict(alpha0=0.5, sigma0=0.8, epochs=30, init="far", far_ratio=0.3, seed=42)
DHS = dict(phi0=5e-4, gamma=0.5)  # best of the phi0/gamma sweep, see README


def run(model_cls, X, label, **extra):
    print(f"[{label}]")
    model = model_cls(**GRID, **TRAIN, **extra)
    model.fit(X)
    qe = model.quantization_error(X)
    dead = model.dead_neuron_ratio(X)
    print(f"  final QE {qe:.4f} | dead neurons {dead:.1%}\n")
    return model


def plot_comparison(som, dhs, X, path="comparison.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    h, w = som.grid_h, som.grid_w
    fig, axes = plt.subplots(2, 4, figsize=(17, 8))

    for row, (m, name) in enumerate([(som, "Standard SOM"), (dhs, "DHS-SOM")]):
        wins = m.win_counts(X).reshape(h, w)
        axes[row, 0].imshow(np.clip(m.initial_weights.reshape(h, w, -1), 0, 1))
        axes[row, 0].set_title(f"{name}: initial weights")
        axes[row, 1].imshow(np.clip(m.weights.reshape(h, w, -1), 0, 1))
        axes[row, 1].set_title(f"{name}: trained weights")
        im = axes[row, 2].imshow(wins, cmap="viridis")
        axes[row, 2].set_title(f"win counts (dead: {(wins == 0).sum()})")
        fig.colorbar(im, ax=axes[row, 2], shrink=0.8)
        for ax in axes[row, :3]:
            ax.set_xticks([]), ax.set_yticks([])

    epochs = np.arange(len(som.history["qe"]))
    axes[0, 3].plot(epochs, som.history["qe"], label="Standard SOM")
    axes[0, 3].plot(epochs, dhs.history["qe"], label="DHS-SOM")
    axes[0, 3].set_title("Quantization error")
    axes[0, 3].set_xlabel("epoch")
    axes[0, 3].legend()

    axes[1, 3].plot(epochs, som.history["dead_ratio"], label="Standard SOM")
    axes[1, 3].plot(epochs, dhs.history["dead_ratio"], label="DHS-SOM")
    axes[1, 3].set_title("Dead neuron ratio (per epoch)")
    axes[1, 3].set_xlabel("epoch")
    axes[1, 3].legend()

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    print(f"saved -> {path}")


if __name__ == "__main__":
    X = make_color_data(seed=0)
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")
    print(f"scenario: far_ratio={TRAIN['far_ratio']}, sigma0={TRAIN['sigma0']} "
          f"(near-strict WTA)\n")

    som = run(SOM, X, "Standard SOM (baseline)")
    dhs = run(DHSSOM, X, f"DHS-SOM (phi0={DHS['phi0']}, gamma={DHS['gamma']})", **DHS)

    print("=" * 52)
    print(f"{'model':<16}{'final QE':>12}{'dead neurons':>16}")
    print(f"{'Standard SOM':<16}{som.quantization_error(X):>12.4f}"
          f"{som.dead_neuron_ratio(X):>15.1%}")
    print(f"{'DHS-SOM':<16}{dhs.quantization_error(X):>12.4f}"
          f"{dhs.dead_neuron_ratio(X):>15.1%}")
    print("=" * 52)

    plot_comparison(som, dhs, X)
