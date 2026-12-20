"""Experiments: original SOM vs DHS-SOM comparison + multi-seed scenarios.

    python experiments.py                 # everything below
    python experiments.py --only legacy   # original single-seed comparison
    python experiments.py --only C        # one scenario (A ... L)
    python experiments.py --only F G S    # several parts; S = sensitivity
                                          # sweeps of the scenarios named with
                                          # it (of all scenarios if alone)
    python experiments.py --only N        # N = neural gas ablation, on top of
                                          # the scenario results already saved
    python experiments.py --replot        # rebuild tables/figures from
                                          # results/results.json, no training

With --only, the parts that are run replace their entries in
results/results.json and everything else in that file is kept.

1. Original comparison (single seed, kept for reference; -> comparison.png)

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

2. Scenarios (see scenarios.py for the protocol)

  WTA regime:           A static, B streaming, C distribution shift
  neighborhood regime:  D static, E distribution shift (adds topographic error)
  generalization:       F, G overlapping clusters; H gradual shift;
                        I, J colors of a photograph; K, L image patches

Every model (SOM with four initializations, DHS-SOM, the adaptive variant,
conscience, FSCL, neural gas, GNG-U, batch k-means) gets the same
random-search budget and is evaluated on 10 seeds.

3. Sensitivity sweeps of the adaptive variant (phi, beta, theta)

4. Part N: ablation of neural gas on the shift and image scenarios (soft
   competition with / without annealing, with re-seeding, other init), with
   the effective number of units as an extra metric

Tables go to results/tables.md, raw curves and the search log to
results/results.json, figures to results/*.png.
"""

import argparse
import os

import numpy as np

from som import SOM, COLOR_BASE, COLOR_NAMES, make_color_data
from dhs_som import DHSSOM
import scenarios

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


# the two numbers reported for this setting since the first version
EXPECTED = {"Standard SOM": (0.0545, 0.778), "DHS-SOM": (0.0491, 0.500)}


def legacy_comparison():
    """Original single-seed experiment plus the same run with other inits."""
    X = make_color_data(seed=0)
    print(f"data: {X.shape[0]} samples, dim {X.shape[1]}")
    print(f"scenario: far_ratio={TRAIN['far_ratio']}, sigma0={TRAIN['sigma0']} "
          f"(near-strict WTA)\n")

    som = run(SOM, X, "Standard SOM (baseline)")
    dhs = run(DHSSOM, X, f"DHS-SOM (phi0={DHS['phi0']}, gamma={DHS['gamma']})", **DHS)

    rows = [("Standard SOM", som), ("DHS-SOM", dhs)]
    # same seed and data, only the initialization of the standard SOM changes
    for init in ("random", "forgy", "kmeans++"):
        model = SOM(**GRID, **{**TRAIN, "init": init}).fit(X, verbose=False)
        rows.append((f"Standard SOM, init={init}", model))

    print("=" * 60)
    print(f"{'model':<32}{'final QE':>12}{'dead neurons':>16}")
    ok = True
    for name, model in rows:
        qe, dead = model.quantization_error(X), model.dead_neuron_ratio(X)
        print(f"{name:<32}{qe:>12.4f}{dead:>15.1%}")
        if name in EXPECTED:
            ok &= (round(qe, 4), round(dead, 3)) == EXPECTED[name]
    print("=" * 60)
    print(f"first two rows match the originally reported numbers: {ok}\n")

    # where did the nodes of each model end up?
    for name, model in rows[:2]:
        alive = model.win_counts(X) > 0
        d2 = ((model.weights[alive][:, None, :] - COLOR_BASE[None]) ** 2).sum(-1)
        per_cluster = np.bincount(d2.argmin(axis=1), minlength=len(COLOR_BASE))
        print(f"{name}: alive nodes per cluster -> "
              + ", ".join(f"{c} {k}" for c, k in zip(COLOR_NAMES, per_cluster)))
        in_range = ~alive & (model.weights.max(axis=1) <= 1.5)
        if in_range.any():
            dist = np.linalg.norm(model.weights[in_range] - X.mean(axis=0), axis=1)
            print(f"  {in_range.sum()} dead nodes inside the data range, mean "
                  f"distance to the data mean {dist.mean():.3f}")
        print(f"  {(~alive & ~in_range).sum()} dead nodes still outside the data range")
    print()

    plot_comparison(som, dhs, X)


if __name__ == "__main__":
    PARTS = ["legacy", *scenarios.SCENARIOS, "S", "N"]
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--only", nargs="+", choices=PARTS, metavar="PART",
                        help="run only these parts (legacy, a scenario letter, "
                             "S = sensitivity sweeps, N = neural gas ablation) "
                             "and merge them into the existing "
                             "<out>/results.json")
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 1,
                        help="worker processes (results do not depend on it)")
    parser.add_argument("--trials", type=int, default=scenarios.N_TRIALS,
                        help="random-search trials per model and scenario")
    parser.add_argument("--seeds", type=int, default=len(scenarios.EVAL_SEEDS),
                        help="number of evaluation seeds (0, 1, ...)")
    parser.add_argument("--out", default="results", help="output directory")
    parser.add_argument("--replot", action="store_true",
                        help="rebuild tables and figures from <out>/results.json")
    args = parser.parse_args()
    have_results = os.path.exists(os.path.join(args.out, "results.json"))

    if args.replot:
        results, sens, abl, abl_sweeps = scenarios.load_results(args.out)
        for res in results.values():
            scenarios.plot_scenario(res, args.out)
        scenarios.plot_sensitivity(sens, results, args.out)
        scenarios.plot_overview(results, args.out)
        scenarios.plot_ablation(abl, abl_sweeps, args.out)
        scenarios.save_results(results, args.out, sens, abl, abl_sweeps)
        raise SystemExit

    parts = args.only or PARTS
    if "legacy" in parts:
        legacy_comparison()

    keys = [k for k in scenarios.SCENARIOS if k in parts]
    if keys or "S" in parts or "N" in parts:
        os.makedirs(args.out, exist_ok=True)
        results, sens, abl, abl_sweeps = {}, {}, {}, {}
        if args.only and have_results:          # keep what is not re-run
            results, sens, abl, abl_sweeps = scenarios.load_results(args.out)
        for key in keys:
            res = scenarios.run_scenario(key, jobs=args.jobs, n_trials=args.trials,
                                         eval_seeds=tuple(range(args.seeds)))
            results[key] = res
            results = {k: results[k] for k in scenarios.SCENARIOS if k in results}
            print(f"\n{scenarios.SCENARIOS[key]['title']}\n"
                  f"{scenarios.scenario_table(res)}\n")
            scenarios.plot_scenario(res, args.out)
            scenarios.save_results(results, args.out, sens, abl,
                                   abl_sweeps)               # after each part
        if "S" in parts:
            sens.update(scenarios.run_sensitivity(results, jobs=args.jobs,
                                                  scenarios=keys or None))
            sens = {k: sens[k] for k in scenarios.SCENARIOS if k in sens}
            scenarios.plot_sensitivity(sens, results, args.out)
        if "N" in parts:
            new, new_sweeps = scenarios.run_ablation(
                results, jobs=args.jobs, n_trials=args.trials,
                scenarios=keys or None)
            abl.update(new)
            abl_sweeps.update(new_sweeps)
            abl = {k: abl[k] for k in scenarios.SCENARIOS if k in abl}
            abl_sweeps = {k: abl_sweeps[k] for k in scenarios.SCENARIOS
                          if k in abl_sweeps}
            scenarios.plot_ablation(abl, abl_sweeps, args.out)
        scenarios.plot_overview(results, args.out)
        scenarios.save_results(results, args.out, sens, abl, abl_sweeps)
