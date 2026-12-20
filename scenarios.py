"""Multi-seed scenario experiments on dead units in competitive learning.

Two regimes, five scenarios (6x6 grid, 30 epochs of 640 samples):

  WTA regime (sigma0 = 0.8: only the winner is updated, i.e. online k-means)
    A  static     one fixed dataset (8 color clusters), available up front:
                  initialization and every epoch use the same 640 samples.
    B  streaming  single pass over a stream of fresh i.i.d. samples; one
                  "epoch" is one block of 640 new samples. Initialization may
                  only use the first CHUNK samples. Metrics are computed on a
                  held-out test set from the same distribution.
    C  shift      abrupt change of the cluster set: epochs 0..14 show 4 of
                  the 8 color clusters, epochs 15..29 the other 4. The 4/4
                  split is drawn at random per seed. Initialization only sees
                  the first phase. Metrics are computed on the data of the
                  *current* phase.

  Neighborhood regime (sigma0 = 3, decaying to 1: a real SOM)
    D  static     the data of A
    E  shift      the data of C
                  Here the lattice matters, so the topographic error is
                  reported next to QE and the dead ratio.

  Generalization (WTA regime, harder data, a reduced set of models)
    F  overlap, static    the data of A with cluster std 0.25 instead of 0.05
    G  overlap, shift     the data of C with cluster std 0.25
    H  gradual shift      the cluster sets of C, cross-faded over ten epochs
                          instead of switched at once
    I  colors, stream     stream of RGB pixels of a photograph (as B: fresh
                          block per epoch, init from the first CHUNK samples,
                          held-out test set)
    J  colors, shift      pixels of one half of the photograph for 15 epochs,
                          then of the other half
    K  patches, stream    as I with 4x4 grayscale patches (16-D)
    L  patches, shift     as J with 4x4 grayscale patches

Protocol (identical for every model):
  - hyperparameters are chosen by random search with the same number of
    trials per model (trial 0 = the model's defaults), scored on TUNE_SEEDS;
  - the selected configuration is then evaluated on EVAL_SEEDS, which are
    disjoint from the tuning seeds, and reported as mean +- std;
  - a seed fixes both the data and the model RNG, so all models with the
    same seed see the same data.

Per-epoch metrics (all on the scenario's evaluation data for that epoch):
  QE   - quantization error (mean distance sample -> BMU)
  dead - fraction of nodes that are the BMU of no evaluation sample
  TE   - topographic error: fraction of samples whose two nearest nodes are
         not lattice neighbors (neighborhood regime only)

On top of the search, run_sensitivity() sweeps the hyperparameters of the
adaptive variant one at a time around its selected configuration.

Part N, run_ablation(), takes neural gas apart on the shift and image
scenarios (C, G, H, I..L): the same protocol for variants that keep only
one of its ingredients (see ablations.py and _build_ablation_models), plus
sweeps of its neighborhood range. It also records a third metric:
  eff  - effective number of units: exp(entropy) of the shares of the
         evaluation samples per unit. N for a uniformly used codebook; it
         drops when units are alive but hardly used, which the dead ratio
         does not show.
"""

import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from som import SOM, COLOR_BASE, make_color_data
from dhs_som import DHSSOM, AdaptiveDHSSOM
from kmeans import BatchKMeans
from baselines import ConscienceSOM, FSCLSOM, NeuralGas, GNGU
from ablations import ConstantRankSOM, NeuralGasReseed

# ------------------------------------------------------------------ settings

GRID = dict(grid_h=6, grid_w=6, dim=3)
N_NODES = GRID["grid_h"] * GRID["grid_w"]
EPOCHS = 30
SIGMA0 = 0.8              # WTA regime: only the winner is updated
SIGMA_TOPO = 3.0          # neighborhood regime: radius 3 decaying to 1
FAR_RATIO = 0.3
NOISE = 0.05
N_PER_EPOCH = 640         # samples per epoch / per stream block
CHUNK = 64                # scenario B: samples available for initialization
N_TEST = 2000             # scenario B: held-out test set size
SHIFT_EPOCH = 15          # abrupt shift: first epoch of the second phase
OVERLAP_NOISE = 0.25      # scenarios F, G: cluster std (NOISE elsewhere)
DRIFT_START = 10          # scenario H: first epoch that contains new clusters
DRIFT_END = 19            # scenario H: first epoch with new clusters only
PATCH = 4                 # scenarios K, L: patch side (PATCH * PATCH gray values)

EVAL_SEEDS = tuple(range(10))
TUNE_SEEDS = (100, 101, 102)
N_TRIALS = 16             # search budget per model and scenario
SEARCH_SEED = 0

# log-uniform search ranges; every model draws N_TRIALS - 1 values from the
# ranges of its own hyperparameters (plus its defaults as trial 0)
SEARCH_SPACE = {
    "alpha0":  (0.05, 1.0),                      # SOM-type models, neural gas
    "phi0":    (1e-5, 1e-1),                     # DHS-SOM
    "gamma":   (0.05, 5.0),                      # DHS-SOM
    "phi":     (1e-3, 1.0),                      # adaptive
    "beta":    (0.02 / N_NODES, 1.0 / N_NODES),  # adaptive, conscience
    "theta":   (0.01, 0.5),                      # adaptive
    "bias":    (0.1, 1000.0),                    # conscience
    "lam0":    (1.0, N_NODES / 2),               # neural gas
    "lam_end": (0.01, 1.0),                      # neural gas
    "lam_c":   (0.05, 5.0),                      # constant rank range (part N)
    "eps_b":   (0.01, 0.5),                      # GNG-U
    "eps_n":   (1e-4, 0.05),                     # GNG-U
    "a_max":   (10.0, 200.0),                    # GNG-U
    "lam":     (20.0, 500.0),                    # GNG-U
    "k":       (1.0, 300.0),                     # GNG-U
}
SEARCH_USERS = {
    "alpha0": "SOM-type models, neural gas", "phi0": "DHS-SOM",
    "gamma": "DHS-SOM", "phi": "Adaptive", "beta": "Adaptive, Conscience",
    "theta": "Adaptive", "bias": "Conscience", "lam0": "Neural gas",
    "lam_end": "Neural gas", "lam_c": "Rank-soft constant (part N)",
    "eps_b": "GNG-U", "eps_n": "GNG-U",
    "a_max": "GNG-U", "lam": "GNG-U", "k": "GNG-U",
}

# scenario groups
CORE_WTA = ("A", "B", "C")
GEN_SCENARIOS = ("F", "G", "H", "I", "J", "K", "L")   # harder data
GEN_ABRUPT = ("G", "J", "L")                         # ... with an abrupt shift

# models of the generalization scenarios (data-driven initialization only)
GEN_MODELS = ("SOM forgy", "SOM kmeans++", "SOM random (sigma0=3)",
              "DHS-SOM forgy", "Adaptive-nearest forgy", "Adaptive-all forgy",
              "Conscience forgy", "FSCL forgy", "Neural gas forgy", "GNG-U",
              "Batch k-means kmeans++")

# one-at-a-time sweeps around the selected configuration of the adaptive
# variant (WTA scenarios; evaluation seeds)
SENS_SCENARIOS = CORE_WTA + GEN_SCENARIOS
SENS_PHI = (0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 0.9, 1.0)
SENS_BETA = tuple(c / N_NODES for c in (0.02, 0.05, 0.1, 0.2, 0.5, 1.0))
SENS_THETA = (0.01, 0.03, 0.1, 0.2, 0.3, 0.5)


def sens_sweeps(scenario):
    """(hyperparameter, values, models) of the sweeps of one scenario."""
    if scenario in CORE_WTA:
        phi_models = ("Adaptive-nearest far", "Adaptive-all far",
                      "Adaptive-nearest forgy", "Adaptive-all forgy")
    else:
        phi_models = ("Adaptive-nearest forgy", "Adaptive-all forgy")
    return [("phi", SENS_PHI, phi_models),
            ("beta", SENS_BETA, ("Adaptive-nearest forgy",)),
            ("theta", SENS_THETA, ("Adaptive-nearest forgy",))]



# part N: what makes neural gas work (shift scenarios and image data)
ABL_SCENARIOS = ("C", "G", "H", "I", "J", "K", "L")
# models of the main experiments that are re-run with their selected
# configuration, to record the effective number of units for them as well
ABL_REFERENCES = ("SOM forgy", "SOM kmeans++", "Adaptive-nearest forgy",
                  "GNG-U", "Neural gas forgy")
LAM_HARD = 1e-3           # "hard end": final range of the annealing
ABL_SWEEPS = [
    ("lam_end", (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0), ("Neural gas forgy",)),
    ("lam0", (0.5, 1.0, 2.0, 4.0, 9.0, 18.0), ("Neural gas forgy",)),
    ("lam_c", (0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0), ("Rank-soft constant forgy",)),
]

# ---------------------------------------------------------------------- data


def sample_clusters(rng, clusters, n_per_cluster, noise=NOISE, clip=True):
    """n_per_cluster noisy samples of each listed color cluster."""
    X = np.vstack([COLOR_BASE[c] + rng.normal(0, noise, size=(n_per_cluster, 3))
                   for c in clusters])
    return np.clip(X, 0.0, 1.0) if clip else X


def sample_from(rng, clusters, n):
    """n i.i.d. samples from the uniform mixture of the listed clusters."""
    labels = rng.choice(np.asarray(clusters), size=n)
    X = COLOR_BASE[labels] + rng.normal(0, NOISE, size=(n, 3))
    return np.clip(X, 0.0, 1.0)


def sample_mixture(rng, n):
    """n i.i.d. samples from the uniform mixture of all eight clusters."""
    labels = rng.integers(len(COLOR_BASE), size=n)
    X = COLOR_BASE[labels] + rng.normal(0, NOISE, size=(n, 3))
    return np.clip(X, 0.0, 1.0)


def static_data(seed):
    """A, D: the original dataset, regenerated per seed."""
    X = make_color_data(n_per_cluster=N_PER_EPOCH // len(COLOR_BASE),
                        noise=NOISE, seed=seed)
    return dict(init=X, train=[X] * EPOCHS, eval=[X] * EPOCHS)


def streaming_data(seed):
    """B: fresh block every epoch, init from the first CHUNK samples only."""
    rng = np.random.default_rng(seed)
    test = sample_mixture(rng, N_TEST)
    blocks = [sample_mixture(rng, N_PER_EPOCH) for _ in range(EPOCHS)]
    return dict(init=blocks[0][:CHUNK], train=blocks, eval=[test] * EPOCHS)


def shift_data(seed, noise=NOISE, clip=True):
    """C, E: random 4/4 split of the clusters, switched at SHIFT_EPOCH."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(COLOR_BASE))
    half = len(COLOR_BASE) // 2
    X1 = sample_clusters(rng, order[:half], N_PER_EPOCH // half, noise, clip)
    X2 = sample_clusters(rng, order[half:], N_PER_EPOCH // half, noise, clip)
    data = [X1] * SHIFT_EPOCH + [X2] * (EPOCHS - SHIFT_EPOCH)
    return dict(init=X1, train=data, eval=data)


def overlap_static_data(seed):
    """F: as A, with overlapping clusters (std OVERLAP_NOISE, not clipped to
    the unit cube, which would pile the samples up on its faces)."""
    rng = np.random.default_rng(seed)
    X = sample_clusters(rng, range(len(COLOR_BASE)),
                        N_PER_EPOCH // len(COLOR_BASE), OVERLAP_NOISE, clip=False)
    return dict(init=X, train=[X] * EPOCHS, eval=[X] * EPOCHS)


def overlap_shift_data(seed):
    """G: as C, with overlapping clusters."""
    return shift_data(seed, OVERLAP_NOISE, clip=False)


def drift_fraction(p):
    """H: share of the samples of epoch p that come from the new clusters."""
    return float(np.clip((p - DRIFT_START + 1) / (DRIFT_END - DRIFT_START + 1),
                         0.0, 1.0))


def gradual_data(seed):
    """H: the 4/4 split of C, cross-faded: the share of the new clusters
    grows linearly from epoch DRIFT_START and reaches 1 at DRIFT_END. Every
    epoch has a fresh block and a separate evaluation block from the same
    mixture; initialization sees the first block (old clusters only)."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(COLOR_BASE))
    half = len(COLOR_BASE) // 2
    old, new = order[:half], order[half:]

    def block(p):
        n_new = int(round(drift_fraction(p) * N_PER_EPOCH))
        return np.vstack([sample_from(rng, old, N_PER_EPOCH - n_new),
                          sample_from(rng, new, n_new)])

    train, evals = [], []
    for p in range(EPOCHS):
        train.append(block(p))
        evals.append(block(p))
    return dict(init=train[0], train=train, eval=evals)


_IMAGE = None


def load_image():
    """The photograph that ships with matplotlib (sample_data/grace_hopper.jpg,
    600 x 512 RGB) as floats in [0, 1]. Used as real data without adding a
    file or a dependency."""
    global _IMAGE
    if _IMAGE is None:
        import matplotlib
        from matplotlib import image as mpimg
        path = os.path.join(matplotlib.get_data_path(), "sample_data",
                            "grace_hopper.jpg")
        _IMAGE = mpimg.imread(path)[..., :3].astype(float) / 255.0
    return _IMAGE


def sample_pixels(rng, img, n):
    """n RGB pixels drawn uniformly from the image region `img`."""
    ys = rng.integers(img.shape[0], size=n)
    xs = rng.integers(img.shape[1], size=n)
    return img[ys, xs]


def sample_patches(rng, img, n):
    """n PATCH x PATCH grayscale patches of the image region `img`, flattened."""
    gray = img.mean(axis=2)
    ys = rng.integers(gray.shape[0] - PATCH + 1, size=n)
    xs = rng.integers(gray.shape[1] - PATCH + 1, size=n)
    off = np.arange(PATCH)
    return gray[ys[:, None, None] + off[None, :, None],
                xs[:, None, None] + off[None, None, :]].reshape(n, -1)


def _image_stream(seed, sampler, shift):
    """Stream of image samples as in B (fresh block per epoch, init from the
    first CHUNK samples, held-out test set). With shift: the top and the
    bottom half of the image, in an order drawn per seed, switched at
    SHIFT_EPOCH; the test set follows the current half."""
    rng = np.random.default_rng(seed)
    img = load_image()
    if shift:
        h = img.shape[0] // 2
        halves = [img[:h], img[h:]]
        if rng.integers(2):
            halves.reverse()
        regions = [halves[0]] * SHIFT_EPOCH + [halves[1]] * (EPOCHS - SHIFT_EPOCH)
        tests = [sampler(rng, half, N_TEST) for half in halves]
        evals = [tests[0]] * SHIFT_EPOCH + [tests[1]] * (EPOCHS - SHIFT_EPOCH)
    else:
        regions = [img] * EPOCHS
        evals = [sampler(rng, img, N_TEST)] * EPOCHS
    blocks = [sampler(rng, region, N_PER_EPOCH) for region in regions]
    return dict(init=blocks[0][:CHUNK], train=blocks, eval=evals)


def colors_stream_data(seed):
    return _image_stream(seed, sample_pixels, shift=False)


def colors_shift_data(seed):
    return _image_stream(seed, sample_pixels, shift=True)


def patches_stream_data(seed):
    return _image_stream(seed, sample_patches, shift=False)


def patches_shift_data(seed):
    return _image_stream(seed, sample_patches, shift=True)


def final_qe(qe):
    return float(qe[-1])


def post_shift_qe(qe):
    return float(np.mean(qe[SHIFT_EPOCH:]))


def drift_qe(qe):
    return float(np.mean(qe[DRIFT_START:]))


_POST = f"mean QE over epochs {SHIFT_EPOCH}..{EPOCHS - 1}"
_BLOCK = f"block ({N_PER_EPOCH} new samples each)"
SCENARIOS = {
    "A": dict(title="A. Static", regime="wta", shift=False, data=static_data,
              criterion=final_qe, criterion_name="final QE", xlabel="epoch",
              stem="scenario_A_static"),
    "B": dict(title="B. Streaming", regime="wta", shift=False, stream=True,
              data=streaming_data, criterion=final_qe,
              criterion_name="final test QE",
              xlabel=f"block ({N_PER_EPOCH} new samples each)",
              stem="scenario_B_streaming"),
    "C": dict(title="C. Distribution shift", regime="wta", shift=True,
              data=shift_data, criterion=post_shift_qe, criterion_name=_POST,
              xlabel="epoch", stem="scenario_C_shift"),
    "D": dict(title="D. Neighborhood SOM, static", regime="topo", shift=False,
              data=static_data, criterion=final_qe, criterion_name="final QE",
              xlabel="epoch", stem="scenario_D_neighborhood_static"),
    "E": dict(title="E. Neighborhood SOM, distribution shift", regime="topo",
              shift=True, data=shift_data, criterion=post_shift_qe,
              criterion_name=_POST, xlabel="epoch",
              stem="scenario_E_neighborhood_shift"),
    # generalization: harder data, WTA regime
    "F": dict(title="F. Overlapping clusters, static", regime="wta", gen=True,
              shift=False, data=overlap_static_data, criterion=final_qe,
              criterion_name="final QE", xlabel="epoch",
              stem="scenario_F_overlap_static"),
    "G": dict(title="G. Overlapping clusters, shift", regime="wta", gen=True,
              shift=True, data=overlap_shift_data, criterion=post_shift_qe,
              criterion_name=_POST, xlabel="epoch",
              stem="scenario_G_overlap_shift"),
    "H": dict(title="H. Gradual shift", regime="wta", gen=True, shift=False,
              drift=True, data=gradual_data, criterion=drift_qe,
              criterion_name=f"mean QE over epochs {DRIFT_START}..{EPOCHS - 1}",
              xlabel=_BLOCK, stem="scenario_H_gradual_shift"),
    "I": dict(title="I. Image colors, stream", regime="wta", gen=True,
              shift=False, stream=True, data=colors_stream_data,
              criterion=final_qe, criterion_name="final test QE",
              xlabel=_BLOCK, stem="scenario_I_colors_stream"),
    "J": dict(title="J. Image colors, shift", regime="wta", gen=True,
              shift=True, stream=True, data=colors_shift_data,
              criterion=post_shift_qe, criterion_name=_POST, xlabel=_BLOCK,
              stem="scenario_J_colors_shift"),
    "K": dict(title="K. Image patches, stream", regime="wta", gen=True,
              shift=False, stream=True, dim=PATCH * PATCH,
              data=patches_stream_data, criterion=final_qe,
              criterion_name="final test QE", xlabel=_BLOCK,
              stem="scenario_K_patches_stream"),
    "L": dict(title="L. Image patches, shift", regime="wta", gen=True,
              shift=True, stream=True, dim=PATCH * PATCH,
              data=patches_shift_data, criterion=post_shift_qe,
              criterion_name=_POST, xlabel=_BLOCK,
              stem="scenario_L_patches_shift"),
}

# -------------------------------------------------------------------- models

# plot colors (fixed per method within a figure), see _plot_curves()
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREEN, VIOLET, RED, GRAY = "#008a17", "#6a4ce2", "#ec4647", "#666666"

ADAPTIVE_DEFAULTS = dict(alpha0=0.5, phi=0.5, beta=1.0 / (5 * N_NODES), theta=0.1)
DHS_DEFAULTS = dict(alpha0=0.5, phi0=5e-4, gamma=0.5)
CONSCIENCE_DEFAULTS = dict(alpha0=0.5, bias=10.0, beta=1e-4)


def _spec(name, cls, fixed, defaults, label, color, plots=(),
          scenarios=("A", "B", "C"), reinit_at_shift=False):
    """plots: (figure, panel) pairs this model is drawn in."""
    return dict(name=name, cls=cls, fixed=fixed, defaults=defaults, label=label,
                color=color, plots=tuple(plots), scenarios=tuple(scenarios),
                reinit_at_shift=reinit_at_shift)


def _build_wta_models():
    models = []
    for init in ("random", "far", "forgy", "kmeans++"):
        if init in ("far", "forgy"):
            label, color, plots = "SOM", BLUE, [("main", init), ("lit", init)]
        else:
            label, plots = f"SOM ({init})", [("main", "base")]
            color = GREEN if init == "kmeans++" else BLUE
        models.append(_spec(f"SOM {init}", SOM, dict(init=init, sigma0=SIGMA0),
                            dict(alpha0=0.5), label, color, plots))
    # reference: the classic remedy, a real lattice neighborhood
    models.append(_spec("SOM random (sigma0=3)", SOM,
                        dict(init="random", sigma0=SIGMA_TOPO), dict(alpha0=0.5),
                        "SOM (random, sigma0=3)", VIOLET, [("main", "base")]))
    for init in ("far", "forgy"):
        models.append(_spec(f"DHS-SOM {init}", DHSSOM,
                            dict(init=init, sigma0=SIGMA0), dict(DHS_DEFAULTS),
                            "DHS-SOM", ORANGE, [("main", init)]))
        # ablation for C: same rule with a pull that never decays
        models.append(_spec(f"DHS-SOM {init} (gamma=0)", DHSSOM,
                            dict(init=init, sigma0=SIGMA0, gamma=0.0),
                            dict(alpha0=0.5, phi0=5e-4), "DHS-SOM (gamma=0)",
                            MAGENTA, [("main", init)], scenarios=("C",)))
        models.append(_spec(f"Adaptive-nearest {init}", AdaptiveDHSSOM,
                            dict(init=init, sigma0=SIGMA0, pull="nearest"),
                            dict(ADAPTIVE_DEFAULTS), "Adaptive (nearest)", AQUA,
                            [("main", init), ("lit", init)]))
        models.append(_spec(f"Adaptive-all {init}", AdaptiveDHSSOM,
                            dict(init=init, sigma0=SIGMA0, pull="all"),
                            dict(ADAPTIVE_DEFAULTS), "Adaptive (all)", YELLOW,
                            [("main", init)]))
    models.append(_spec("Batch k-means kmeans++", BatchKMeans,
                        dict(init="kmeans++"), {}, "Batch k-means (kmeans++)",
                        RED, [("main", "base")]))
    # reference for C: knows the shift time and re-seeds on the new data
    models.append(_spec("Batch k-means kmeans++ (oracle re-init)", BatchKMeans,
                        dict(init="kmeans++"), {},
                        "Batch k-means (oracle re-init)", GRAY,
                        [("main", "base")], scenarios=("C",),
                        reinit_at_shift=True))
    # literature baselines
    for init in ("far", "forgy"):
        models.append(_spec(f"Conscience {init}", ConscienceSOM,
                            dict(init=init, sigma0=SIGMA0),
                            dict(CONSCIENCE_DEFAULTS), "Conscience", GREEN,
                            [("lit", init)]))
        models.append(_spec(f"FSCL {init}", FSCLSOM,
                            dict(init=init, sigma0=SIGMA0), dict(alpha0=0.5),
                            "FSCL", VIOLET, [("lit", init)]))
        models.append(_spec(f"Neural gas {init}", NeuralGas, dict(init=init),
                            dict(alpha0=0.5, lam0=N_NODES / 2, lam_end=0.01),
                            "Neural gas", RED, [("lit", init)]))
    # GNG-U starts from two samples whatever the initialization scheme
    models.append(_spec("GNG-U", GNGU, {},
                        dict(eps_b=0.2, eps_n=0.006, a_max=50.0, lam=100.0, k=3.0),
                        "GNG-U", MAGENTA, [("lit", "far"), ("lit", "forgy")]))
    # the generalization scenarios use the data-initialized models only
    for m in models:
        if m["name"] in GEN_MODELS:
            m["scenarios"] += GEN_SCENARIOS
        elif m["reinit_at_shift"]:
            m["scenarios"] += GEN_ABRUPT
    return models


def _build_topo_models():
    """Lattice models with a real neighborhood (sigma0 = SIGMA_TOPO)."""
    models = []
    for init in ("random", "forgy"):
        fixed = dict(init=init, sigma0=SIGMA_TOPO)
        plots, sc = [("topo", init)], ("D", "E")
        models += [
            _spec(f"SOM {init}", SOM, dict(fixed), dict(alpha0=0.5),
                  "SOM", BLUE, plots, sc),
            _spec(f"DHS-SOM {init}", DHSSOM, dict(fixed), dict(DHS_DEFAULTS),
                  "DHS-SOM", ORANGE, plots, sc),
            _spec(f"Adaptive-nearest {init}", AdaptiveDHSSOM,
                  dict(fixed, pull="nearest"), dict(ADAPTIVE_DEFAULTS),
                  "Adaptive (nearest)", AQUA, plots, sc),
            _spec(f"Adaptive-all {init}", AdaptiveDHSSOM,
                  dict(fixed, pull="all"), dict(ADAPTIVE_DEFAULTS),
                  "Adaptive (all)", YELLOW, plots, sc),
            _spec(f"Conscience {init}", ConscienceSOM, dict(fixed),
                  dict(CONSCIENCE_DEFAULTS), "Conscience", GREEN, plots, sc),
        ]
    return models


def _build_ablation_models():
    """Part N. Neural gas is soft (every unit moves, by rank) and annealed
    (wide range early, narrow late); each variant keeps or drops one piece:

      Neural gas forgy (hard end)    annealing, but hard from mid-training
                                     on: the range ends at LAM_HARD, so it is
                                     below 0.16 from epoch 14 (the second
                                     nearest unit then takes < 0.2% of the
                                     winner's step)
      Rank-soft constant forgy       softness without annealing
      SOM forgy (sigma0=1)           constant softness over the lattice
                                     instead of the distance rank (the four
                                     lattice neighbors take 61% of the step)
      Neural gas kmeans++            another initialization
      Neural gas + re-seeding forgy  neural gas plus the gate of the
                                     adaptive variant
    """
    ng = dict(alpha0=0.5, lam0=N_NODES / 2, lam_end=0.01)
    gate = {k: ADAPTIVE_DEFAULTS[k] for k in ("phi", "beta", "theta")}
    return [
        _spec("Neural gas forgy (hard end)", NeuralGas,
              dict(init="forgy", lam_end=LAM_HARD),
              dict(alpha0=0.5, lam0=N_NODES / 2), "Neural gas, hard end",
              ORANGE, scenarios=()),
        _spec("Rank-soft constant forgy", ConstantRankSOM, dict(init="forgy"),
              dict(alpha0=0.5, lam_c=1.0), "Constant rank range", VIOLET,
              scenarios=()),
        _spec("SOM forgy (sigma0=1)", SOM, dict(init="forgy", sigma0=1.0),
              dict(alpha0=0.5), "SOM (sigma0=1)", YELLOW, scenarios=()),
        _spec("Neural gas kmeans++", NeuralGas, dict(init="kmeans++"),
              dict(ng), "Neural gas (kmeans++)", GRAY, scenarios=()),
        _spec("Neural gas + re-seeding forgy", NeuralGasReseed,
              dict(init="forgy"), dict(ng, **gate), "Neural gas + re-seeding",
              GREEN, scenarios=()),
    ]


MODELS = {"wta": _build_wta_models(), "topo": _build_topo_models()}
ABLATION_MODELS = _build_ablation_models()
MODEL_BY_NAME = {regime: {m["name"]: m for m in models}
                 for regime, models in MODELS.items()}
# not part of any scenario's model set (models_for), but known to run_one
MODEL_BY_NAME["wta"].update({m["name"]: m for m in ABLATION_MODELS})


def models_for(scenario):
    regime = SCENARIOS[scenario]["regime"]
    return [m for m in MODELS[regime] if scenario in m["scenarios"]]

# -------------------------------------------------------------------- search


def sample_trials(spec, n_trials):
    """Trial 0 is the model's defaults; the rest is log-uniform random search.

    Each hyperparameter has its own RNG stream keyed by its name, so two
    models sharing a hyperparameter (e.g. alpha0) are tried on exactly the
    same values of it.
    """
    trials = [dict(spec["defaults"])]
    if not spec["defaults"]:
        return trials                       # nothing to tune (batch k-means)
    draws = {}
    for name in spec["defaults"]:
        lo, hi = SEARCH_SPACE[name]
        rng = np.random.default_rng([SEARCH_SEED, zlib.crc32(name.encode())])
        draws[name] = np.exp(rng.uniform(np.log(lo), np.log(hi),
                                         size=max(n_trials - 1, 0)))
    for t in range(n_trials - 1):
        trials.append({name: float(draws[name][t]) for name in spec["defaults"]})
    return trials

# ----------------------------------------------------------------------- run


def effective_units(counts):
    """exp(entropy) of the usage distribution given by per-unit sample counts."""
    p = counts[counts > 0] / counts.sum()
    return float(np.exp(-(p * np.log(p)).sum()))


def run_one(task):
    """Train one model on one seed of one scenario; returns per-epoch curves
    (qe, dead, te, eff). te is None outside the neighborhood regime."""
    scenario, name, seed, params = task
    cfg = SCENARIOS[scenario]
    topo = cfg["regime"] == "topo"
    spec = MODEL_BY_NAME[cfg["regime"]][name]
    data = cfg["data"](seed)
    grid = dict(GRID, dim=cfg.get("dim", GRID["dim"]))
    model = spec["cls"](**grid, epochs=EPOCHS, far_ratio=FAR_RATIO, seed=seed,
                        **spec["fixed"], **params)
    model.init_weights(data["init"])
    qe, dead, te, eff = [], [], [], []
    for p in range(EPOCHS):
        if spec["reinit_at_shift"] and p == SHIFT_EPOCH:
            model.init_weights(data["train"][p])
        model.train_epoch(data["train"][p], p)
        qe.append(model.quantization_error(data["eval"][p]))
        dead.append(model.dead_neuron_ratio(data["eval"][p]))
        eff.append(effective_units(model.win_counts(data["eval"][p])))
        if topo:
            te.append(model.topographic_error(data["eval"][p]))
    return qe, dead, (te if topo else None), eff


def _map(tasks, jobs):
    if jobs <= 1:
        return [run_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(run_one, tasks, chunksize=4))


def run_scenario(scenario, jobs=1, n_trials=N_TRIALS, eval_seeds=EVAL_SEEDS,
                 tune_seeds=TUNE_SEEDS, specs=None, preset=None, with_eff=False):
    """Search + evaluation of every model on one scenario.

    specs    : models to run (default: the scenario's own model set)
    preset   : {model name: hyperparameters} for models that skip the search
    with_eff : also keep the effective number of units per epoch
    """
    cfg = SCENARIOS[scenario]
    topo = cfg["regime"] == "topo"
    specs = models_for(scenario) if specs is None else specs
    preset = preset or {}

    # --- search: same number of trials for every model
    trials = {m["name"]: ([dict(preset[m["name"]])] if m["name"] in preset
                          else sample_trials(m, n_trials)) for m in specs}
    tasks = [(scenario, name, seed, params)
             for name, plist in trials.items() if len(plist) > 1
             for params in plist for seed in tune_seeds]
    print(f"[{cfg['title']}] search: {len(tasks)} runs "
          f"({n_trials} trials x {len(tune_seeds)} seeds per model)", flush=True)
    out = iter(_map(tasks, jobs))
    search, best = {}, {}
    for name, plist in trials.items():
        if len(plist) == 1:
            best[name] = plist[0]
            continue
        log = []
        for params in plist:
            runs = [next(out) for _ in tune_seeds]
            entry = dict(
                params=params,
                score=float(np.mean([cfg["criterion"](r[0]) for r in runs])),
                dead=float(np.mean([r[1][-1] for r in runs])))
            if topo:
                entry["te"] = float(np.mean([r[2][-1] for r in runs]))
            log.append(entry)
        search[name] = log
        best[name] = plist[int(np.argmin([e["score"] for e in log]))]

    # --- evaluation on seeds disjoint from the tuning seeds
    tasks = [(scenario, m["name"], seed, best[m["name"]])
             for m in specs for seed in eval_seeds]
    print(f"[{cfg['title']}] evaluation: {len(tasks)} runs "
          f"({len(eval_seeds)} seeds per model)", flush=True)
    out = iter(_map(tasks, jobs))
    models = {}
    for m in specs:
        runs = [next(out) for _ in eval_seeds]
        # rounded once here, so tables built in memory and tables rebuilt
        # from results.json (load_results) are identical
        entry = dict(
            params=best[m["name"]],
            qe=np.round([r[0] for r in runs], 6),   # (n_seeds, EPOCHS)
            dead=np.round([r[1] for r in runs], 6),
        )
        if topo:
            entry["te"] = np.round([r[2] for r in runs], 6)
        if with_eff:
            entry["eff"] = np.round([r[3] for r in runs], 6)
        models[m["name"]] = entry
    return dict(scenario=scenario, models=models, search=search,
                eval_seeds=list(eval_seeds), tune_seeds=list(tune_seeds),
                n_trials=n_trials)


def run_sensitivity(all_res, jobs=1, scenarios=None):
    """One-at-a-time sweeps around the selected configuration of the adaptive
    variant, on the evaluation seeds of each scenario in SENS_SCENARIOS
    (restricted to `scenarios` if given).

    Returns {scenario: {param: dict(values, models={name: dict(crit, dead)})}}
    with crit / dead of shape (n_values, n_seeds).
    """
    chosen = {s: all_res[s] for s in SENS_SCENARIOS
              if s in all_res and (scenarios is None or s in scenarios)}
    return _run_sweeps(chosen, sens_sweeps, jobs, "Sensitivity")


def _run_sweeps(all_res, sweeps_of, jobs, label):
    """One-at-a-time sweeps: for every scenario in all_res and every
    (hyperparameter, values, models) of sweeps_of(scenario), each model is
    re-run on the evaluation seeds with that hyperparameter replaced."""
    plan, tasks = [], []
    for scenario, res in all_res.items():
        for param, values, names in sweeps_of(scenario):
            for name in names:
                base = res["models"][name]["params"]
                for v in values:
                    plan.append((scenario, param, values, name))
                    tasks += [(scenario, name, seed, {**base, param: float(v)})
                              for seed in res["eval_seeds"]]
    print(f"[{label}] {len(tasks)} runs", flush=True)
    out = iter(_map(tasks, jobs))
    sens = {}
    for scenario, param, values, name in plan:
        crit_fn = SCENARIOS[scenario]["criterion"]
        runs = [next(out) for _ in all_res[scenario]["eval_seeds"]]
        sweep = sens.setdefault(scenario, {}).setdefault(
            param, dict(values=[float(v) for v in values], models={}))
        m = sweep["models"].setdefault(name, dict(crit=[], dead=[]))
        m["crit"].append([round(crit_fn(r[0]), 6) for r in runs])
        m["dead"].append([round(r[1][-1], 6) for r in runs])
    for sweeps in sens.values():
        for sweep in sweeps.values():
            for m in sweep["models"].values():
                m["crit"], m["dead"] = np.array(m["crit"]), np.array(m["dead"])
    return sens


def run_ablation(all_res, jobs=1, n_trials=N_TRIALS, scenarios=None):
    """Part N: the ablation models on every scenario of ABL_SCENARIOS that
    is in all_res (restricted to `scenarios` if given), with the protocol
    and the seeds of the main run of that scenario. The reference models
    are re-run with the configuration selected there, which must reproduce
    their curves exactly.

    Returns (results, sweeps): {scenario: result as from run_scenario, with
    "eff"} and the sweeps of ABL_SWEEPS in the format of run_sensitivity.
    """
    refs = [MODEL_BY_NAME["wta"][name] for name in ABL_REFERENCES]
    abl = {}
    for scenario in ABL_SCENARIOS:
        if scenario not in all_res or (scenarios is not None
                                       and scenario not in scenarios):
            continue
        main = all_res[scenario]
        preset = {name: main["models"][name]["params"] for name in ABL_REFERENCES}
        res = run_scenario(scenario, jobs=jobs, n_trials=n_trials,
                           eval_seeds=tuple(main["eval_seeds"]),
                           tune_seeds=tuple(main["tune_seeds"]),
                           specs=refs + ABLATION_MODELS, preset=preset,
                           with_eff=True)
        for name in ABL_REFERENCES:
            if not np.array_equal(res["models"][name]["qe"],
                                  main["models"][name]["qe"]):
                raise RuntimeError(f"{scenario}: the re-run of {name} differs "
                                   f"from the main results")
        abl[scenario] = res
    sweeps = _run_sweeps(abl, lambda scenario: ABL_SWEEPS, jobs, "Ablation sweeps")
    return abl, sweeps

# -------------------------------------------------------------------- tables


def _ms(x, pct=False):
    """mean +- std over seeds."""
    if pct:
        return f"{100 * x.mean():.1f} ± {100 * x.std():.1f}"
    return f"{x.mean():.4f} ± {x.std():.4f}"


def _ms1(x):
    """mean +- std over seeds, one decimal."""
    return f"{x.mean():.1f} ± {x.std():.1f}"


def _fmt_params(params):
    return ", ".join(f"{k}={v:.3g}" for k, v in params.items()) or "-"


def _criterion(res):
    crit_fn = SCENARIOS[res["scenario"]]["criterion"]
    return {name: np.array([crit_fn(q) for q in m["qe"]])
            for name, m in res["models"].items()}


def scenario_table(res, reference="SOM forgy"):
    """Markdown table, rows sorted by the scenario's selection criterion.

    The last-but-one column counts on how many evaluation seeds the model is
    strictly better than `reference` on that criterion (paired: same seed,
    same data).
    """
    scenario = res["scenario"]
    cfg = SCENARIOS[scenario]
    topo, shift = cfg["regime"] == "topo", cfg["shift"]
    crit = _criterion(res)
    n = len(res["eval_seeds"])
    e0, e1, last = SHIFT_EPOCH - 1, SHIFT_EPOCH, EPOCHS - 1

    # (header, cell function of (model entry, criterion values))
    before = e0 if shift else DRIFT_START - 1 if cfg.get("drift") else None
    if cfg.get("drift"):
        cols = [(f"mean QE from drift onset ({DRIFT_START}..{last})",
                 lambda m, c: _ms(c)),
                (f"QE @{before} (pre-drift)", lambda m, c: _ms(m["qe"][:, before])),
                (f"final QE (@{last})", lambda m, c: _ms(m["qe"][:, -1]))]
    elif cfg.get("stream") and not shift:
        cols = [("final test QE", lambda m, c: _ms(m["qe"][:, -1])),
                ("mean test QE over stream", lambda m, c: _ms(m["qe"].mean(axis=1)))]
    elif shift:
        cols = [(f"post-shift mean QE ({e1}..{last})", lambda m, c: _ms(c)),
                (f"QE @{e0} (pre-shift)", lambda m, c: _ms(m["qe"][:, e0])),
                (f"QE @{e1}", lambda m, c: _ms(m["qe"][:, e1])),
                (f"final QE (@{last})", lambda m, c: _ms(m["qe"][:, -1]))]
    else:
        cols = [("final QE", lambda m, c: _ms(m["qe"][:, -1]))]
    for key, label in (("te", "TE %"), ("dead", "dead %")):
        if key == "te" and not topo:
            continue
        if before is not None:
            cols.append((f"{label} @{before}",
                         lambda m, c, key=key: _ms(m[key][:, before], pct=True)))
        cols.append((f"final {label}",
                     lambda m, c, key=key: _ms(m[key][:, -1], pct=True)))
    if all("eff" in m for m in res["models"].values()):     # part N only
        if before is not None:
            cols.append((f"eff. units @{before}",
                         lambda m, c: _ms1(m["eff"][:, before])))
        if shift:
            cols.append((f"eff. units @{e1}", lambda m, c: _ms1(m["eff"][:, e1])))
        cols.append(("final eff. units", lambda m, c: _ms1(m["eff"][:, -1])))

    head = (["model"] + [h for h, _ in cols]
            + [f"better than {reference} (seeds of {n})", "selected hyperparameters"])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name in sorted(crit, key=lambda k: crit[k].mean()):
        m = res["models"][name]
        wins = ("-" if name == reference
                else str(int((crit[name] < crit[reference]).sum())))
        cells = [fn(m, crit[name]) for _, fn in cols]
        lines.append("| " + " | ".join([name] + cells + [wins, _fmt_params(m["params"])]) + " |")
    return "\n".join(lines)


def search_summary_table(res, reference="SOM forgy"):
    """Markdown: how much each model depends on tuning. Best / median / worst
    selection score over its search trials (tuning seeds), the score of its
    defaults (trial 0), and the number of trials that beat the best trial of
    `reference`."""
    ref_best = min(t["score"] for t in res["search"][reference])
    head = ["model", "best", "median", "worst", "defaults",
            f"trials better than the best {reference} trial"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name, log in sorted(res["search"].items(),
                            key=lambda kv: float(np.median([t["score"] for t in kv[1]]))):
        sc = np.array([t["score"] for t in log])
        better = "-" if name == reference else f"{int((sc < ref_best).sum())} of {len(sc)}"
        lines.append(f"| {name} | {sc.min():.4f} | {np.median(sc):.4f} | "
                     f"{sc.max():.4f} | {sc[0]:.4f} | {better} |")
    return "\n".join(lines)


def sensitivity_table(res, names, key):
    """Search log of a model family: the selection score of every trial,
    sorted by hyperparameter `key`. All `names` must share the same trials
    (same hyperparameters -> same draws, see sample_trials)."""
    logs = [res["search"][name] for name in names]
    params = [t["params"] for t in logs[0]]
    others = [k for k in params[0] if k != key]
    head = [key] + others + names
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for t in sorted(range(len(params)), key=lambda i: params[i][key]):
        cells = [f"{params[t][k]:.3g}" for k in [key] + others]
        cells += [f"{log[t]['score']:.4f}" for log in logs]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def sensitivity_sections(res):
    """Markdown: how the selection score depends on the pull strength
    (search log, tuning seeds)."""
    scenario = res["scenario"]
    cfg = SCENARIOS[scenario]
    if cfg.get("gen"):
        inits = ("forgy",)
    else:
        inits = ("far", "forgy") if cfg["regime"] == "wta" else ("random", "forgy")
    best_forgy = min(t["score"] for t in res["search"]["SOM forgy"])
    groups = [("Adaptive: score vs pull coefficient `phi`", "phi",
               [f"Adaptive-{pull} {init}" for init in inits
                for pull in ("nearest", "all")]),
              ("DHS-SOM: score vs initial pull `phi0`", "phi0",
               [f"DHS-SOM {init}" for init in inits]),
              ("Conscience: score vs bias factor `bias`", "bias",
               [f"Conscience {init}" for init in inits])]
    if scenario == "C":
        groups.append(("DHS-SOM with a constant pull (gamma=0): score vs `phi0`",
                       "phi0", ["DHS-SOM far (gamma=0)", "DHS-SOM forgy (gamma=0)"]))
    parts = []
    for title, key, names in groups:
        parts += [f"### {scenario}: search log, {title}\n",
                  f"Score = {cfg['criterion_name']}, mean over the tuning seeds, "
                  f"one row per search trial. Best trial of `SOM forgy` for "
                  f"comparison: {best_forgy:.4f}.\n",
                  sensitivity_table(res, names, key), ""]
    return parts


def sweep_sections(sens):
    """Markdown: one-at-a-time sweeps (evaluation seeds)."""
    parts = []
    for scenario, sweeps in sens.items():
        cfg = SCENARIOS[scenario]
        for param, sweep in sweeps.items():
            names = list(sweep["models"])
            head = [param] + names
            lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
            for i, v in enumerate(sweep["values"]):
                cells = [f"{_ms(sweep['models'][n]['crit'][i])} "
                         f"(dead {100 * sweep['models'][n]['dead'][i].mean():.1f}%)"
                         for n in names]
                lines.append("| " + " | ".join([f"{v:.3g}"] + cells) + " |")
            parts += [f"### {scenario}: sweep of `{param}`\n",
                      f"{cfg['criterion_name']} (mean ± std over the evaluation "
                      f"seeds) and final dead ratio; all other hyperparameters "
                      f"at the selected configuration.\n",
                      "\n".join(lines), ""]
    return parts


# overview across the WTA scenarios: the models of the generalization
# scenarios, which run in A, B, C as well
OVERVIEW = (("stationary data", ("A", "B", "F", "I", "K")),
            ("distribution shift", ("C", "G", "H", "J", "L")))
OVERVIEW_MODELS = GEN_MODELS + ("Batch k-means kmeans++ (oracle re-init)",)


def overview_ratios(res, reference="SOM forgy"):
    """{model: per-seed ratio of its selection criterion to `reference`}
    (paired: same seed, same data)."""
    crit = _criterion(res)
    return {name: crit[name] / crit[reference]
            for name in OVERVIEW_MODELS if name in crit}


def overview_sections(all_res, reference="SOM forgy"):
    """Markdown: one row per model, one column per scenario."""
    if not any(SCENARIOS[k].get("gen") for k in all_res):
        return []
    parts = ["## Overview of the WTA scenarios\n",
             f"Selection criterion of each scenario (mean over the evaluation "
             f"seeds); in brackets its ratio to {reference} (mean of the "
             f"per-seed ratios) and the final dead ratio.\n"]
    for label, keys in OVERVIEW:
        keys = [k for k in keys if k in all_res]
        if not keys:
            continue
        crit = {k: _criterion(all_res[k]) for k in keys}
        ratio = {k: overview_ratios(all_res[k], reference) for k in keys}
        head = ["model"] + [SCENARIOS[k]["title"] for k in keys]
        lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
        for name in OVERVIEW_MODELS:
            if not any(name in crit[k] for k in keys):
                continue
            cells = []
            for k in keys:
                if name not in crit[k]:
                    cells.append("-")
                    continue
                dead = 100 * all_res[k]["models"][name]["dead"][:, -1].mean()
                cells.append(f"{crit[k][name].mean():.4f} "
                             f"({ratio[k][name].mean():.2f}x, {dead:.0f}% dead)")
            lines.append("| " + " | ".join([name] + cells) + " |")
        parts += [f"### Overview: {label}\n", "\n".join(lines), ""]
    return parts


def ablation_ratios(res, reference="SOM forgy"):
    """{model: per-seed ratio of its selection criterion to `reference`}."""
    crit = _criterion(res)
    return {name: crit[name] / crit[reference] for name in crit}


def ablation_sections(abl, sweeps, reference="SOM forgy"):
    """Markdown of part N: overview, one table per scenario, sweeps."""
    if not abl:
        return []
    parts = ["## Part N: what makes neural gas work\n",
             f"Selection criterion of each scenario (mean over the evaluation "
             f"seeds); in brackets its ratio to {reference} (mean of the "
             f"per-seed ratios) and the final effective number of units "
             f"(of {N_NODES}). The first {len(ABL_REFERENCES)} rows are "
             f"models of the main experiments, re-run with the configuration "
             f"selected there.\n"]
    crit = {k: _criterion(res) for k, res in abl.items()}
    ratio = {k: ablation_ratios(res, reference) for k, res in abl.items()}
    head = ["model"] + [SCENARIOS[k]["title"] for k in abl]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for name in ABL_REFERENCES + tuple(m["name"] for m in ABLATION_MODELS):
        cells = [f"{crit[k][name].mean():.4f} ({ratio[k][name].mean():.2f}x, "
                 f"{abl[k]['models'][name]['eff'][:, -1].mean():.1f} eff.)"
                 for k in abl]
        lines.append("| " + " | ".join([name] + cells) + " |")
    parts += ["### N: overview\n", "\n".join(lines), ""]
    for scenario, res in abl.items():
        cfg = SCENARIOS[scenario]
        parts += [f"### N: scenario {cfg['title']}\n",
                  f"Selection criterion: {cfg['criterion_name']} "
                  f"(mean over tuning seeds {res['tune_seeds']}); "
                  f"evaluation seeds {res['eval_seeds']}; "
                  f"{res['n_trials']} search trial(s) per ablation model.\n",
                  scenario_table(res, reference), ""]
    parts += ["## Part N: sweeps of the neighborhood range\n"]
    parts += [p.replace("### ", "### N, ", 1) if p.startswith("### ") else p
              for p in sweep_sections(sweeps)]
    return parts


def search_space_table():
    lines = ["| hyperparameter | range (log-uniform) | used by |", "|---|---|---|"]
    for name, (lo, hi) in SEARCH_SPACE.items():
        lines.append(f"| `{name}` | [{lo:.3g}, {hi:.3g}] | {SEARCH_USERS[name]} |")
    return "\n".join(lines)

# --------------------------------------------------------------------- plots

INK, INK2, GRIDLINE, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

FIGURES = {
    "main": dict(suffix="", note="", rows=("qe", "dead"),
                 panels=[("far", 'init="far"'), ("forgy", 'init="forgy"'),
                         ("base", "other baselines")]),
    "lit": dict(suffix="_baselines", note=" (literature baselines)",
                rows=("qe", "dead"),
                panels=[("far", 'init="far"'), ("forgy", 'init="forgy"')]),
    "topo": dict(suffix="", note="", rows=("qe", "te", "dead"),
                 panels=[("random", 'init="random"'), ("forgy", 'init="forgy"')]),
    # generalization scenarios: panels borrow the model groups of the
    # figures above, given as (figure, panel)
    "gen": dict(suffix="", note="", rows=("qe", "dead"),
                panels=[(("main", "forgy"), "DHS-type models"),
                        (("lit", "forgy"), "literature baselines"),
                        (("main", "base"), "references")]),
}
ROWS = {
    "qe": dict(label="quantization error (log scale)", scale=1.0, log=True),
    "te": dict(label="topographic error (%)", scale=100.0, log=False),
    "dead": dict(label="dead nodes (%)", scale=100.0, log=False),
}


def _pyplot():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _style(ax):
    ax.grid(True, color=GRIDLINE, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=INK2, labelsize=9)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def _log_axis(axis):
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter
    axis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    axis.set_minor_formatter(NullFormatter())


def _titles(fig, title, subtitle):
    fig.text(0.01, 0.985, title, color=INK, fontsize=12, ha="left", va="top")
    fig.text(0.01, 0.985 - 0.26 / fig.get_figheight(), subtitle, color=INK2,
             fontsize=9.5, ha="left", va="top")


def _protocol_note(res):
    return (f"mean ± 1 std over {len(res['eval_seeds'])} seeds; hyperparameters "
            f"selected by random search ({res['n_trials']} trial(s) per model)")


def _plot_curves(res, figure, out_dir):
    """Per-epoch curves (seed mean, +-1 std band) as small multiples: one
    column per group of models, one row per metric, colors fixed per method."""
    plt = _pyplot()
    scenario = res["scenario"]
    cfg, fcfg = SCENARIOS[scenario], FIGURES[figure]
    panels, rows = fcfg["panels"], fcfg["rows"]
    epochs = np.arange(EPOCHS)
    height = 3.3 * len(rows) + 1.0
    fig, axes = plt.subplots(len(rows), len(panels), sharex=True, sharey="row",
                             figsize=(5 * len(panels), height), squeeze=False)

    for col, (panel, panel_title) in enumerate(panels):
        for spec in models_for(scenario):
            group = panel if isinstance(panel, tuple) else (figure, panel)
            if group not in spec["plots"]:
                continue
            m = res["models"][spec["name"]]
            style = "--" if spec["reinit_at_shift"] else "-"
            for row, key in enumerate(rows):
                scale = ROWS[key]["scale"]
                mean = scale * m[key].mean(axis=0)
                std = scale * m[key].std(axis=0)
                ax = axes[row, col]
                ax.fill_between(epochs, mean - std, mean + std,
                                color=spec["color"], alpha=0.15, linewidth=0)
                ax.plot(epochs, mean, style, color=spec["color"], linewidth=2,
                        label=spec["label"])
        axes[0, col].set_title(panel_title, color=INK, fontsize=11, loc="left")
        axes[-1, col].set_xlabel(cfg["xlabel"], color=INK2)
        # one legend per column, below the plots so it never covers a curve
        handles, labels = axes[0, col].get_legend_handles_labels()
        axes[-1, col].legend(handles, labels, frameon=False, fontsize=9,
                             labelcolor=INK2, ncol=2, loc="upper center",
                             bbox_to_anchor=(0.5, -0.2))

    for row, key in enumerate(rows):
        axes[row, 0].set_ylabel(ROWS[key]["label"], color=INK2)
        for ax in axes[row]:
            _style(ax)
            if cfg["shift"]:
                ax.axvline(SHIFT_EPOCH - 0.5, color=AXIS, linewidth=1)
            if cfg.get("drift"):        # epochs with both cluster sets
                ax.axvspan(DRIFT_START - 0.5, DRIFT_END - 0.5, color="#f0f0f0",
                           linewidth=0, zorder=0)
            if ROWS[key]["log"]:
                ax.set_yscale("log")
                _log_axis(ax.yaxis)
            else:
                ax.set_ylim(-3, 100)
    mark = (("shift", SHIFT_EPOCH - 0.5) if cfg["shift"]
            else ("drift", DRIFT_START - 0.5) if cfg.get("drift") else None)
    if mark:
        for ax in axes[0]:
            ax.annotate(mark[0], (mark[1], 1.0),
                        xycoords=("data", "axes fraction"), xytext=(4, -10),
                        textcoords="offset points", color=INK2, fontsize=9)

    _titles(fig, f"Scenario {cfg['title']}{fcfg['note']}", _protocol_note(res))
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / height))
    path = os.path.join(out_dir, f"{cfg['stem']}{fcfg['suffix']}.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


def plot_tradeoff(res, out_dir):
    """Neighborhood regime: every search trial in the (QE, TE) plane, one
    panel per method (its trials in color, all other trials in gray)."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    scenario = res["scenario"]
    cfg = SCENARIOS[scenario]
    methods = [("SOM", BLUE), ("DHS-SOM", ORANGE), ("Adaptive-nearest", AQUA),
               ("Adaptive-all", YELLOW), ("Conscience", GREEN)]
    inits = (("random", "o"), ("forgy", "^"))
    everything = np.array([(t["score"], 100 * t["te"])
                           for log in res["search"].values() for t in log])
    fig, axes = plt.subplots(1, len(methods), figsize=(3.4 * len(methods), 4.8),
                             sharex=True, sharey=True)
    for ax, (method, color) in zip(axes, methods):
        ax.scatter(everything[:, 0], everything[:, 1], s=14, color="#d5d5d5",
                   linewidths=0)
        for init, marker in inits:
            log = res["search"][f"{method} {init}"]
            xy = np.array([(t["score"], 100 * t["te"]) for t in log])
            ax.scatter(xy[:, 0], xy[:, 1], s=46, marker=marker, color=color,
                       edgecolors="white", linewidths=0.9, zorder=3)
            sel = int(np.argmin(xy[:, 0]))         # the configuration selected
            ax.scatter(xy[sel, 0], xy[sel, 1], s=150, marker=marker,
                       facecolors="none", edgecolors=INK, linewidths=1.4, zorder=4)
        ax.set_title(method, color=INK, fontsize=11, loc="left")
        ax.set_xscale("log")
        _log_axis(ax.xaxis)
        ax.set_ylim(-3, 100)
        ax.set_xlabel(f"{cfg['criterion_name']} (log scale)", color=INK2, fontsize=9)
        _style(ax)
    axes[0].set_ylabel("final topographic error (%)", color=INK2)
    handles = [Line2D([], [], marker=m, linestyle="", color=INK2, markersize=7,
                      label=f'init="{i}"') for i, m in inits]
    handles += [Line2D([], [], marker="o", linestyle="", markersize=11,
                       markerfacecolor="none", markeredgecolor=INK,
                       label="selected (lowest QE)"),
                Line2D([], [], marker="o", linestyle="", color="#d5d5d5",
                       markersize=5, label="trials of the other methods")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2,
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    _titles(fig, f"Scenario {cfg['title']}: quantization vs topology, all search trials",
            f"one point per search trial ({res['n_trials']} per model), mean over "
            f"the tuning seeds; lower left is better")
    fig.tight_layout(rect=(0, 0.07, 1, 0.88))
    path = os.path.join(out_dir, f"{cfg['stem']}_tradeoff.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


def plot_scenario(res, out_dir):
    """All figures of one scenario."""
    cfg = SCENARIOS[res["scenario"]]
    if cfg.get("gen"):
        _plot_curves(res, "gen", out_dir)
    elif cfg["regime"] == "wta":
        _plot_curves(res, "main", out_dir)
        _plot_curves(res, "lit", out_dir)
    else:
        _plot_curves(res, "topo", out_dir)
        plot_tradeoff(res, out_dir)


def plot_sensitivity(sens, all_res, out_dir):
    """Selection criterion vs pull coefficient phi (evaluation seeds)."""
    _plot_phi(sens, all_res, out_dir, CORE_WTA, "sensitivity_phi.png",
              "Adaptive variant: sensitivity to the pull coefficient phi")
    _plot_phi(sens, all_res, out_dir, GEN_SCENARIOS,
              "sensitivity_phi_generalization.png",
              "Adaptive variant: sensitivity to phi, generalization scenarios")


def _plot_phi(sens, all_res, out_dir, keys, fname, title, max_cols=4):
    """One panel per scenario, with the standard SOM (forgy) as reference line."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    scenarios = [s for s in keys if s in sens and "phi" in sens[s] and s in all_res]
    if not scenarios:
        return
    ncols = min(len(scenarios), max_cols)
    nrows = -(-len(scenarios) // ncols)
    height = 4.3 * nrows + 0.5
    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, height),
                             squeeze=False)
    colors = {"nearest": AQUA, "all": YELLOW}
    with_far = False
    for ax in axes.ravel()[len(scenarios):]:
        ax.axis("off")
    for ax, scenario in zip(axes.ravel(), scenarios):
        cfg, sweep = SCENARIOS[scenario], sens[scenario]["phi"]
        values = np.array(sweep["values"])
        for name, m in sweep["models"].items():
            pull, init = name.split()[0].split("-")[1], name.split()[1]
            with_far |= init == "far"
            mean, std = m["crit"].mean(axis=1), m["crit"].std(axis=1)
            ax.fill_between(values, mean - std, mean + std, color=colors[pull],
                            alpha=0.15, linewidth=0)
            ax.plot(values, mean, "-" if init == "forgy" else "--",
                    color=colors[pull], linewidth=2, marker="o", markersize=4)
        ref = _criterion(all_res[scenario])["SOM forgy"].mean()
        ax.axhline(ref, color=BLUE, linewidth=1.5)
        ax.annotate("SOM (forgy)", (0.0, ref), xytext=(3, 4),
                    textcoords="offset points", color=INK2, fontsize=9)
        ax.set_yscale("log")
        _log_axis(ax.yaxis)
        ax.set_title(cfg["title"], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("pull coefficient phi", color=INK2)
        ax.set_ylabel(f"{cfg['criterion_name']} (log scale)", color=INK2)
        ax.set_xlim(0, 1.03)
        _style(ax)
    handles = [Line2D([], [], color=AQUA, linewidth=2, label="Adaptive (nearest)"),
               Line2D([], [], color=YELLOW, linewidth=2, label="Adaptive (all)")]
    if with_far:
        handles += [Line2D([], [], color=INK2, linewidth=2, label='init="forgy"'),
                    Line2D([], [], color=INK2, linewidth=2, linestyle="--",
                           label='init="far"')]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2,
               ncol=4, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    n = len(all_res[scenarios[0]]["eval_seeds"])
    _titles(fig, title,
            f"mean ± 1 std over {n} evaluation seeds; all other hyperparameters "
            f"at the selected configuration")
    fig.tight_layout(rect=(0, 0.34 / height, 1, 1 - 0.58 / height))
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


def plot_overview(all_res, out_dir, cap=2.0):
    """Every WTA scenario at a glance: selection criterion of each model
    relative to SOM (forgy) on the same seed (mean, +-1 std over seeds).
    Top row: stationary data; bottom row: distribution shift."""
    if not any(SCENARIOS[k].get("gen") for k in all_res):
        return
    plt = _pyplot()
    labels = [n.replace(" forgy", "").replace(" kmeans++ (", " (")
              .replace("Batch k-means kmeans++", "Batch k-means")
              for n in OVERVIEW_MODELS]
    ypos = np.arange(len(OVERVIEW_MODELS))[::-1]
    ncols = max(len(keys) for _, keys in OVERVIEW)
    fig, axes = plt.subplots(len(OVERVIEW), ncols, figsize=(3.1 * ncols + 1.6, 8.6),
                             sharey=True, squeeze=False)
    for row, (label, keys) in enumerate(OVERVIEW):
        for col in range(ncols):
            ax = axes[row, col]
            if col >= len(keys) or keys[col] not in all_res:
                ax.axis("off")
                continue
            ratios = overview_ratios(all_res[keys[col]])
            ax.axvline(1.0, color=AXIS, linewidth=1)
            for name, y in zip(OVERVIEW_MODELS, ypos):
                if name not in ratios:
                    continue
                mean, std = ratios[name].mean(), ratios[name].std()
                if mean > cap:              # off the scale: mark and label it
                    ax.plot(cap, y, marker=">", color=BLUE, markersize=7)
                    ax.annotate(f"{mean:.1f}x", (cap, y), xytext=(-8, 0),
                                textcoords="offset points", ha="right",
                                va="center", color=INK2, fontsize=8)
                    continue
                ax.plot([mean - std, min(mean + std, cap)], [y, y], color=BLUE,
                        linewidth=2, alpha=0.45, solid_capstyle="round")
                ax.plot(mean, y, "o", color=BLUE, markersize=6,
                        markeredgecolor="white", markeredgewidth=0.8)
            ax.set_title(SCENARIOS[keys[col]]["title"], color=INK, fontsize=10,
                         loc="left")
            ax.set_xlim(right=cap * 1.03)
            _style(ax)
            if row == len(OVERVIEW) - 1:
                ax.set_xlabel("criterion relative to SOM (forgy)", color=INK2,
                              fontsize=9)
        first = next((ax for ax in axes[row] if ax.axison), None)
        if first is not None:               # leftmost panel that is drawn
            first.set_yticks(ypos)
            first.set_yticklabels(labels, color=INK, fontsize=9)
            first.tick_params(labelleft=True)
            first.set_ylabel(label, color=INK2)
    n = len(next(iter(all_res.values()))["eval_seeds"])
    _titles(fig, "All WTA scenarios: selection criterion relative to SOM (forgy)",
            f"mean ± 1 std of the per-seed ratio over {n} evaluation seeds; "
            f"left of 1 is better; top row stationary data, bottom row "
            f"distribution shift")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / 8.6))
    path = os.path.join(out_dir, "overview.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


# part N: rows of the overview figure and curves of the per-epoch figure
ABL_ROWS = ABL_REFERENCES + ("Neural gas forgy (hard end)",
                             "Rank-soft constant forgy", "SOM forgy (sigma0=1)",
                             "Neural gas kmeans++",
                             "Neural gas + re-seeding forgy")
ABL_CURVES = ("SOM forgy", "Adaptive-nearest forgy", "Neural gas forgy",
              "Neural gas forgy (hard end)", "Rank-soft constant forgy",
              "Neural gas + re-seeding forgy")
ABL_CURVE_SCENARIOS = ("C", "G", "J", "L")


def plot_ablation(abl, sweeps, out_dir):
    """All figures of part N."""
    if not abl:
        return
    _plot_ablation_overview(abl, out_dir)
    _plot_ablation_curves(abl, out_dir)
    _plot_ablation_range(abl, sweeps, out_dir)


def _plot_ablation_overview(abl, out_dir, cap=1.3, max_cols=4):
    """Selection criterion of every model of part N relative to SOM (forgy)
    on the same seed, one panel per scenario."""
    plt = _pyplot()
    keys = list(abl)
    ncols = min(len(keys), max_cols)
    nrows = -(-len(keys) // ncols)
    height = 3.6 * nrows + 0.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols + 2.4, height),
                             sharey=True, squeeze=False)
    ypos = np.arange(len(ABL_ROWS))[::-1]
    split = ypos[len(ABL_REFERENCES) - 1] - 0.5      # references above the line
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax, key in zip(axes.ravel(), keys):
        ratios = ablation_ratios(abl[key])
        ax.axvline(1.0, color=AXIS, linewidth=1)
        ax.axhline(split, color=GRIDLINE, linewidth=1)
        for name, y in zip(ABL_ROWS, ypos):
            color = BLUE if name in ABL_REFERENCES else ORANGE
            mean, std = ratios[name].mean(), ratios[name].std()
            if mean > cap:                  # off the scale: mark and label it
                ax.plot(cap, y, marker=">", color=color, markersize=7)
                ax.annotate(f"{mean:.2f}x", (cap, y), xytext=(-8, 0),
                            textcoords="offset points", ha="right",
                            va="center", color=INK2, fontsize=8)
                continue
            ax.plot([mean - std, min(mean + std, cap)], [y, y], color=color,
                    linewidth=2, alpha=0.45, solid_capstyle="round")
            ax.plot(mean, y, "o", color=color, markersize=6,
                    markeredgecolor="white", markeredgewidth=0.8)
        ax.set_title(SCENARIOS[key]["title"], color=INK, fontsize=10, loc="left")
        ax.set_xlim(right=cap * 1.02)
        ax.set_xlabel("criterion relative to SOM (forgy)", color=INK2, fontsize=9)
        _style(ax)
    for row in axes:
        row[0].set_yticks(ypos)
        row[0].set_yticklabels([n.replace(" forgy", "") for n in ABL_ROWS],
                               color=INK, fontsize=9)
    n = len(abl[keys[0]]["eval_seeds"])
    _titles(fig, "Part N: what makes neural gas work",
            f"mean ± 1 std of the per-seed ratio over {n} evaluation seeds; left "
            f"of 1 is better; blue: models of the main experiments, orange: "
            f"ablations")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.6 / height))
    path = os.path.join(out_dir, "ablation_overview.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


def _plot_ablation_curves(abl, out_dir):
    """Quantization error and effective number of units per epoch on the
    scenarios with an abrupt shift."""
    plt = _pyplot()
    keys = [k for k in ABL_CURVE_SCENARIOS if k in abl]
    if not keys:
        return
    rows = (("qe", "quantization error (log scale)"),
            ("eff", f"effective units (of {N_NODES})"))
    epochs = np.arange(EPOCHS)
    height = 3.3 * len(rows) + 1.3
    fig, axes = plt.subplots(len(rows), len(keys), sharex=True,
                             figsize=(4.2 * len(keys), height), squeeze=False)
    for col, key in enumerate(keys):
        cfg = SCENARIOS[key]
        for name in ABL_CURVES:
            spec = MODEL_BY_NAME["wta"][name]
            m = abl[key]["models"][name]
            for row, (metric, _) in enumerate(rows):
                mean, std = m[metric].mean(axis=0), m[metric].std(axis=0)
                axes[row, col].fill_between(epochs, mean - std, mean + std,
                                            color=spec["color"], alpha=0.15,
                                            linewidth=0)
                axes[row, col].plot(epochs, mean, color=spec["color"],
                                    linewidth=2, label=spec["label"])
        axes[0, col].set_title(cfg["title"], color=INK, fontsize=11, loc="left")
        axes[-1, col].set_xlabel(cfg["xlabel"], color=INK2, fontsize=9)
        axes[0, col].set_yscale("log")
        _log_axis(axes[0, col].yaxis)
        axes[1, col].set_ylim(0, N_NODES)
        for ax in axes[:, col]:
            _style(ax)
            ax.axvline(SHIFT_EPOCH - 0.5, color=AXIS, linewidth=1)
        axes[0, col].annotate("shift", (SHIFT_EPOCH - 0.5, 1.0),
                              xycoords=("data", "axes fraction"), xytext=(4, -10),
                              textcoords="offset points", color=INK2, fontsize=9)
    for row, (_, label) in enumerate(rows):
        axes[row, 0].set_ylabel(label, color=INK2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, fontsize=9, labelcolor=INK2,
               ncol=len(labels), loc="lower center", bbox_to_anchor=(0.5, 0.0))
    _titles(fig, "Part N: quantization error and codebook usage around an "
                 "abrupt shift", _protocol_note(abl[keys[0]]))
    fig.tight_layout(rect=(0, 0.4 / height, 1, 1 - 0.6 / height))
    path = os.path.join(out_dir, "ablation_curves.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")


def _plot_ablation_range(abl, sweeps, out_dir, max_cols=4, cap=1.3):
    """Selection criterion (relative to SOM forgy on the same seed) vs the
    late neighborhood range: neural gas as a function of its final range,
    and the constant range without annealing."""
    plt = _pyplot()
    from matplotlib.lines import Line2D
    keys = [k for k in abl if k in sweeps]
    if not keys:
        return
    lines = (("lam_end", "Neural gas forgy", RED),
             ("lam_c", "Rank-soft constant forgy", VIOLET))
    ncols = min(len(keys), max_cols)
    nrows = -(-len(keys) // ncols)
    height = 3.9 * nrows + 0.9
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, height),
                             sharey=True, squeeze=False)
    for ax in axes.ravel()[len(keys):]:
        ax.axis("off")
    for ax, key in zip(axes.ravel(), keys):
        ref = _criterion(abl[key])["SOM forgy"]          # per seed
        for param, name, color in lines:
            sweep = sweeps[key][param]
            values = np.array(sweep["values"])
            ratio = sweep["models"][name]["crit"] / ref
            mean, std = ratio.mean(axis=1), ratio.std(axis=1)
            ax.fill_between(values, mean - std, mean + std, color=color,
                            alpha=0.15, linewidth=0)
            ax.plot(values, mean, color=color, linewidth=2, marker="o",
                    markersize=4)
        ax.axhline(1.0, color=BLUE, linewidth=1.5)
        ax.set_xscale("log")
        ax.set_ylim(0.4, cap)                # larger ratios run off the top
        ax.set_title(SCENARIOS[key]["title"], color=INK, fontsize=11, loc="left")
        ax.set_xlabel("neighborhood range (log scale)", color=INK2, fontsize=9)
        ax.tick_params(labelleft=True)
        _style(ax)
    for row in axes:
        row[0].set_ylabel("criterion relative to SOM (forgy)", color=INK2)
    handles = [Line2D([], [], color=RED, linewidth=2, marker="o", markersize=4,
                      label="neural gas: range at the end of the annealing (lam_end)"),
               Line2D([], [], color=VIOLET, linewidth=2, marker="o", markersize=4,
                      label="constant range, no annealing (lam_c)"),
               Line2D([], [], color=BLUE, linewidth=1.5, label="SOM (forgy), WTA")]
    fig.legend(handles=handles, frameon=False, fontsize=9, labelcolor=INK2,
               ncol=3, loc="lower center", bbox_to_anchor=(0.5, 0.0))
    n = len(abl[keys[0]]["eval_seeds"])
    _titles(fig, "Part N: how soft does the competition have to stay?",
            f"mean ± 1 std of the per-seed ratio over {n} evaluation seeds; below "
            f"1 is better; all other hyperparameters at the selected configuration")
    fig.tight_layout(rect=(0, 0.34 / height, 1, 1 - 0.58 / height))
    path = os.path.join(out_dir, "ablation_range.png")
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")

# ---------------------------------------------------------------------- save


def _dump_scenarios(all_res):
    return {scenario: dict(
                eval_seeds=res["eval_seeds"], tune_seeds=res["tune_seeds"],
                n_trials=res["n_trials"], search=res["search"],
                models={name: {k: (v.tolist() if isinstance(v, np.ndarray) else v)
                               for k, v in m.items()}
                        for name, m in res["models"].items()})
            for scenario, res in all_res.items()}


def _dump_sweeps(sens):
    return {s: {p: dict(values=sw["values"],
                        models={n: dict(crit=m["crit"].tolist(),
                                        dead=m["dead"].tolist())
                                for n, m in sw["models"].items()})
                for p, sw in sweeps.items()}
            for s, sweeps in (sens or {}).items()}


def save_results(all_res, out_dir, sens=None, abl=None, abl_sweeps=None):
    """Write tables.md (all tables) and results.json (curves, search log,
    sensitivity sweeps, part N)."""
    parts = ["## Search space\n", search_space_table(), ""]
    for scenario, res in all_res.items():
        cfg = SCENARIOS[scenario]
        parts += [f"## Scenario {cfg['title']}\n",
                  f"Selection criterion: {cfg['criterion_name']} "
                  f"(mean over tuning seeds {res['tune_seeds']}); "
                  f"evaluation seeds {res['eval_seeds']}.\n",
                  scenario_table(res), ""]
        parts += [f"### {scenario}: search summary\n",
                  f"Score = {cfg['criterion_name']}, mean over the tuning seeds; "
                  f"{res['n_trials']} trial(s) per model, sorted by the median.\n",
                  search_summary_table(res), ""]
        parts += sensitivity_sections(res)
    parts += overview_sections(all_res)
    if sens:
        parts += ["## Sensitivity of the adaptive variant\n"] + sweep_sections(sens)
    parts += ablation_sections(abl or {}, abl_sweeps or {})
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(parts))
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(dict(search_space=SEARCH_SPACE,
                       scenarios=_dump_scenarios(all_res),
                       sensitivity=_dump_sweeps(sens),
                       ablation=_dump_scenarios(abl or {}),
                       ablation_sweeps=_dump_sweeps(abl_sweeps)), f)
    print(f"saved -> {os.path.join(out_dir, 'tables.md')}, "
          f"{os.path.join(out_dir, 'results.json')}")


def _load_scenarios(dump):
    all_res = {}
    for scenario, d in dump.items():
        models = {name: {k: (np.array(v) if k != "params" else v)
                         for k, v in m.items()}
                  for name, m in d["models"].items()}
        all_res[scenario] = dict(scenario=scenario, models=models,
                                 search=d["search"], eval_seeds=d["eval_seeds"],
                                 tune_seeds=d["tune_seeds"], n_trials=d["n_trials"])
    return all_res


def _load_sweeps(dump):
    return {s: {p: dict(values=sw["values"],
                        models={n: dict(crit=np.array(m["crit"]),
                                        dead=np.array(m["dead"]))
                                for n, m in sw["models"].items()})
                for p, sw in sweeps.items()}
            for s, sweeps in dump.items()}


def load_results(out_dir):
    """Read results.json back: (results as returned by run_scenario,
    sensitivity as returned by run_sensitivity, results and sweeps of part N
    as returned by run_ablation)."""
    with open(os.path.join(out_dir, "results.json"), encoding="utf-8") as f:
        dump = json.load(f)
    return (_load_scenarios(dump["scenarios"]),
            _load_sweeps(dump.get("sensitivity", {})),
            _load_scenarios(dump.get("ablation", {})),
            _load_sweeps(dump.get("ablation_sweeps", {})))
