"""Multi-seed scenario experiments: static (A), streaming (B), shift (C).

All scenarios use the dead-neuron regime of the original experiment
(6x6 grid, sigma0=0.8 -> strict WTA, 30 epochs of 640 samples) and differ
only in what data the model gets to see, and when:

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

Protocol (identical for every model):
  - hyperparameters are chosen by random search with the same number of
    trials per model (trial 0 = the model's defaults), scored on TUNE_SEEDS;
  - the selected configuration is then evaluated on EVAL_SEEDS, which are
    disjoint from the tuning seeds, and reported as mean +- std;
  - a seed fixes both the data and the model RNG, so all models with the
    same seed see the same data.

Per-epoch metrics (both on the scenario's evaluation data for that epoch):
  QE   - quantization error (mean distance sample -> BMU)
  dead - fraction of nodes that are the BMU of no evaluation sample
"""

import json
import os
import zlib
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from som import SOM, COLOR_BASE, make_color_data
from dhs_som import DHSSOM, AdaptiveDHSSOM
from kmeans import BatchKMeans

# ------------------------------------------------------------------ settings

GRID = dict(grid_h=6, grid_w=6, dim=3)
N_NODES = GRID["grid_h"] * GRID["grid_w"]
EPOCHS = 30
SIGMA0 = 0.8              # strict WTA: only the winner is updated
FAR_RATIO = 0.3
NOISE = 0.05
N_PER_EPOCH = 640         # samples per epoch / per stream block
CHUNK = 64                # scenario B: samples available for initialization
N_TEST = 2000             # scenario B: held-out test set size
SHIFT_EPOCH = 15          # scenario C: first epoch of the second phase

EVAL_SEEDS = tuple(range(10))
TUNE_SEEDS = (100, 101, 102)
N_TRIALS = 16             # search budget per model and scenario
SEARCH_SEED = 0

# log-uniform search ranges; every model draws N_TRIALS - 1 values from the
# ranges of its own hyperparameters (plus its defaults as trial 0)
SEARCH_SPACE = {
    "alpha0": (0.05, 1.0),                    # all online models
    "phi0":   (1e-5, 1e-1),                   # DHS-SOM
    "gamma":  (0.05, 5.0),                    # DHS-SOM
    "phi":    (1e-3, 1.0),                    # adaptive
    "beta":   (0.02 / N_NODES, 1.0 / N_NODES),  # adaptive
    "theta":  (0.01, 0.5),                    # adaptive
}

# ---------------------------------------------------------------------- data


def sample_clusters(rng, clusters, n_per_cluster):
    """n_per_cluster noisy samples of each listed color cluster."""
    X = np.vstack([COLOR_BASE[c] + rng.normal(0, NOISE, size=(n_per_cluster, 3))
                   for c in clusters])
    return np.clip(X, 0.0, 1.0)


def sample_mixture(rng, n):
    """n i.i.d. samples from the uniform mixture of all eight clusters."""
    labels = rng.integers(len(COLOR_BASE), size=n)
    X = COLOR_BASE[labels] + rng.normal(0, NOISE, size=(n, 3))
    return np.clip(X, 0.0, 1.0)


def static_data(seed):
    """A: the original dataset, regenerated per seed."""
    X = make_color_data(n_per_cluster=N_PER_EPOCH // len(COLOR_BASE),
                        noise=NOISE, seed=seed)
    return dict(init=X, train=[X] * EPOCHS, eval=[X] * EPOCHS)


def streaming_data(seed):
    """B: fresh block every epoch, init from the first CHUNK samples only."""
    rng = np.random.default_rng(seed)
    test = sample_mixture(rng, N_TEST)
    blocks = [sample_mixture(rng, N_PER_EPOCH) for _ in range(EPOCHS)]
    return dict(init=blocks[0][:CHUNK], train=blocks, eval=[test] * EPOCHS)


def shift_data(seed):
    """C: random 4/4 split of the clusters, switched at SHIFT_EPOCH."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(COLOR_BASE))
    half = len(COLOR_BASE) // 2
    X1 = sample_clusters(rng, order[:half], N_PER_EPOCH // half)
    X2 = sample_clusters(rng, order[half:], N_PER_EPOCH // half)
    data = [X1] * SHIFT_EPOCH + [X2] * (EPOCHS - SHIFT_EPOCH)
    return dict(init=X1, train=data, eval=data)


def final_qe(qe):
    return float(qe[-1])


def post_shift_qe(qe):
    return float(np.mean(qe[SHIFT_EPOCH:]))


SCENARIOS = {
    "A": dict(title="A. Static", data=static_data, criterion=final_qe,
              criterion_name="final QE", xlabel="epoch",
              file="scenario_A_static.png"),
    "B": dict(title="B. Streaming", data=streaming_data, criterion=final_qe,
              criterion_name="final test QE",
              xlabel=f"block ({N_PER_EPOCH} new samples each)",
              file="scenario_B_streaming.png"),
    "C": dict(title="C. Distribution shift", data=shift_data,
              criterion=post_shift_qe,
              criterion_name=f"mean QE over epochs {SHIFT_EPOCH}..{EPOCHS - 1}",
              xlabel="epoch", file="scenario_C_shift.png"),
}

# -------------------------------------------------------------------- models

# plot colors (fixed per method), see plot_scenario()
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
GREEN, VIOLET, RED, GRAY = "#008a17", "#6a4ce2", "#ec4647", "#666666"

ADAPTIVE_DEFAULTS = dict(alpha0=0.5, phi=0.5, beta=1.0 / (5 * N_NODES), theta=0.1)


def _spec(name, cls, fixed, defaults, panel, label, color, scenarios="ABC",
          reinit_at_shift=False):
    return dict(name=name, cls=cls, fixed=fixed, defaults=defaults, panel=panel,
                label=label, color=color, scenarios=scenarios,
                reinit_at_shift=reinit_at_shift)


def _build_models():
    models = []
    for init in ("random", "far", "forgy", "kmeans++"):
        panel = {"far": "far", "forgy": "forgy"}.get(init, "base")
        label = "SOM" if panel != "base" else f"SOM ({init})"
        color = GREEN if init == "kmeans++" else BLUE
        models.append(_spec(f"SOM {init}", SOM, dict(init=init, sigma0=SIGMA0),
                            dict(alpha0=0.5), panel, label, color))
    # reference: the classic remedy, a real lattice neighborhood
    models.append(_spec("SOM random (sigma0=3)", SOM,
                        dict(init="random", sigma0=3.0), dict(alpha0=0.5),
                        "base", "SOM (random, sigma0=3)", VIOLET))
    for init in ("far", "forgy"):
        models.append(_spec(f"DHS-SOM {init}", DHSSOM,
                            dict(init=init, sigma0=SIGMA0),
                            dict(alpha0=0.5, phi0=5e-4, gamma=0.5),
                            init, "DHS-SOM", ORANGE))
        # ablation for C: same rule with a pull that never decays
        models.append(_spec(f"DHS-SOM {init} (gamma=0)", DHSSOM,
                            dict(init=init, sigma0=SIGMA0, gamma=0.0),
                            dict(alpha0=0.5, phi0=5e-4),
                            init, "DHS-SOM (gamma=0)", MAGENTA, scenarios="C"))
        for pull, color in (("nearest", AQUA), ("all", YELLOW)):
            models.append(_spec(f"Adaptive-{pull} {init}", AdaptiveDHSSOM,
                                dict(init=init, sigma0=SIGMA0, pull=pull),
                                dict(ADAPTIVE_DEFAULTS), init,
                                f"Adaptive ({pull})", color))
    models.append(_spec("Batch k-means kmeans++", BatchKMeans,
                        dict(init="kmeans++"), {}, "base",
                        "Batch k-means (kmeans++)", RED))
    # reference for C: knows the shift time and re-seeds on the new data
    models.append(_spec("Batch k-means kmeans++ (oracle re-init)", BatchKMeans,
                        dict(init="kmeans++"), {}, "base",
                        "Batch k-means (oracle re-init)", GRAY, scenarios="C",
                        reinit_at_shift=True))
    return models


MODELS = _build_models()
MODEL_BY_NAME = {m["name"]: m for m in MODELS}


def models_for(scenario):
    return [m for m in MODELS if scenario in m["scenarios"]]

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


def run_one(task):
    """Train one model on one seed of one scenario; returns per-epoch curves."""
    scenario, name, seed, params = task
    spec = MODEL_BY_NAME[name]
    data = SCENARIOS[scenario]["data"](seed)
    model = spec["cls"](**GRID, epochs=EPOCHS, far_ratio=FAR_RATIO, seed=seed,
                        **spec["fixed"], **params)
    model.init_weights(data["init"])
    qe, dead = [], []
    for p in range(EPOCHS):
        if spec["reinit_at_shift"] and p == SHIFT_EPOCH:
            model.init_weights(data["train"][p])
        model.train_epoch(data["train"][p], p)
        qe.append(model.quantization_error(data["eval"][p]))
        dead.append(model.dead_neuron_ratio(data["eval"][p]))
    return qe, dead


def _map(tasks, jobs):
    if jobs <= 1:
        return [run_one(t) for t in tasks]
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        return list(pool.map(run_one, tasks, chunksize=4))


def run_scenario(scenario, jobs=1, n_trials=N_TRIALS, eval_seeds=EVAL_SEEDS,
                 tune_seeds=TUNE_SEEDS):
    """Search + evaluation of every model on one scenario."""
    cfg = SCENARIOS[scenario]
    specs = models_for(scenario)

    # --- search: same number of trials for every model
    trials = {m["name"]: sample_trials(m, n_trials) for m in specs}
    tasks = [(scenario, name, seed, params)
             for name, plist in trials.items() if len(plist) > 1
             for params in plist for seed in tune_seeds]
    print(f"[{cfg['title']}] search: {len(tasks)} runs "
          f"({n_trials} trials x {len(tune_seeds)} seeds per model)")
    out = iter(_map(tasks, jobs))
    search, best = {}, {}
    for name, plist in trials.items():
        if len(plist) == 1:
            best[name] = plist[0]
            continue
        scores = [float(np.mean([cfg["criterion"](next(out)[0])
                                 for _ in tune_seeds])) for _ in plist]
        search[name] = [dict(params=p, score=s) for p, s in zip(plist, scores)]
        best[name] = plist[int(np.argmin(scores))]

    # --- evaluation on seeds disjoint from the tuning seeds
    tasks = [(scenario, m["name"], seed, best[m["name"]])
             for m in specs for seed in eval_seeds]
    print(f"[{cfg['title']}] evaluation: {len(tasks)} runs "
          f"({len(eval_seeds)} seeds per model)")
    out = iter(_map(tasks, jobs))
    models = {}
    for m in specs:
        runs = [next(out) for _ in eval_seeds]
        # rounded once here, so tables built in memory and tables rebuilt
        # from results.json (load_results) are identical
        models[m["name"]] = dict(
            params=best[m["name"]],
            qe=np.round([r[0] for r in runs], 6),   # (n_seeds, EPOCHS)
            dead=np.round([r[1] for r in runs], 6),
        )
    return dict(scenario=scenario, models=models, search=search,
                eval_seeds=list(eval_seeds), tune_seeds=list(tune_seeds),
                n_trials=n_trials)

# -------------------------------------------------------------------- tables


def _ms(x, pct=False):
    """mean +- std over seeds."""
    if pct:
        return f"{100 * x.mean():.1f} ± {100 * x.std():.1f}"
    return f"{x.mean():.4f} ± {x.std():.4f}"


def _fmt_params(params):
    return ", ".join(f"{k}={v:.3g}" for k, v in params.items()) or "-"


def scenario_table(res, reference="SOM forgy"):
    """Markdown table, rows sorted by the scenario's selection criterion.

    The last column counts on how many evaluation seeds the model is strictly
    better than `reference` on that criterion (paired: same seed, same data).
    """
    scenario = res["scenario"]
    cfg = SCENARIOS[scenario]
    crit = {name: np.array([cfg["criterion"](q) for q in m["qe"]])
            for name, m in res["models"].items()}
    n = len(res["eval_seeds"])
    if scenario == "A":
        head = ["model", "final QE", "final dead %"]
    elif scenario == "B":
        head = ["model", "final test QE", "mean test QE over stream", "final dead %"]
    else:
        e0, e1 = SHIFT_EPOCH - 1, SHIFT_EPOCH
        head = ["model", f"post-shift mean QE ({e1}..{EPOCHS - 1})",
                f"QE @{e0} (pre-shift)", f"QE @{e1}", f"final QE (@{EPOCHS - 1})",
                f"dead % @{e0}", "final dead %"]
    head += [f"better than {reference} (seeds of {n})", "selected hyperparameters"]
    rows = []
    for name in sorted(crit, key=lambda k: crit[k].mean()):
        m = res["models"][name]
        qe, dead = m["qe"], m["dead"]
        if scenario == "A":
            cells = [_ms(qe[:, -1]), _ms(dead[:, -1], pct=True)]
        elif scenario == "B":
            cells = [_ms(qe[:, -1]), _ms(qe.mean(axis=1)), _ms(dead[:, -1], pct=True)]
        else:
            cells = [_ms(crit[name]), _ms(qe[:, e0]), _ms(qe[:, e1]), _ms(qe[:, -1]),
                     _ms(dead[:, e0], pct=True), _ms(dead[:, -1], pct=True)]
        wins = "-" if name == reference else str(int((crit[name] < crit[reference]).sum()))
        rows.append([name] + cells + [wins, _fmt_params(m["params"])])
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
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
    """Markdown: how the selection score depends on the pull strength."""
    scenario = res["scenario"]
    crit = SCENARIOS[scenario]["criterion_name"]
    best_forgy = min(t["score"] for t in res["search"]["SOM forgy"])
    groups = [("Adaptive: score vs pull coefficient `phi`", "phi",
               [f"Adaptive-{pull} {init}" for init in ("far", "forgy")
                for pull in ("nearest", "all")]),
              ("DHS-SOM: score vs initial pull `phi0`", "phi0",
               ["DHS-SOM far", "DHS-SOM forgy"])]
    if scenario == "C":
        groups.append(("DHS-SOM with a constant pull (gamma=0): score vs `phi0`",
                       "phi0", ["DHS-SOM far (gamma=0)", "DHS-SOM forgy (gamma=0)"]))
    parts = []
    for title, key, names in groups:
        parts += [f"### {title}\n",
                  f"Score = {crit}, mean over the tuning seeds, one row per "
                  f"search trial. Best trial of `SOM forgy` for comparison: "
                  f"{best_forgy:.4f}.\n",
                  sensitivity_table(res, names, key), ""]
    return parts


def search_space_table():
    lines = ["| hyperparameter | range (log-uniform) | used by |", "|---|---|---|"]
    users = {"alpha0": "all online models", "phi0": "DHS-SOM", "gamma": "DHS-SOM",
             "phi": "Adaptive", "beta": "Adaptive", "theta": "Adaptive"}
    for name, (lo, hi) in SEARCH_SPACE.items():
        lines.append(f"| `{name}` | [{lo:.3g}, {hi:.3g}] | {users[name]} |")
    return "\n".join(lines)

# --------------------------------------------------------------------- plots

PANELS = [("far", 'init="far"'), ("forgy", 'init="forgy"'),
          ("base", "other baselines")]


def plot_scenario(res, out_dir):
    """QE and dead-ratio curves (seed mean, +-1 std band) as small multiples:
    one column per group of models, colors fixed per method."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter

    ink, ink2, grid, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    scenario = res["scenario"]
    cfg = SCENARIOS[scenario]
    epochs = np.arange(EPOCHS)
    fig, axes = plt.subplots(2, 3, figsize=(15, 7.6), sharex=True, sharey="row")

    for col, (panel, panel_title) in enumerate(PANELS):
        for spec in models_for(scenario):
            if spec["panel"] != panel:
                continue
            m = res["models"][spec["name"]]
            style = "--" if spec["reinit_at_shift"] else "-"
            for row, (key, scale) in enumerate((("qe", 1.0), ("dead", 100.0))):
                mean = scale * m[key].mean(axis=0)
                std = scale * m[key].std(axis=0)
                ax = axes[row, col]
                ax.fill_between(epochs, mean - std, mean + std,
                                color=spec["color"], alpha=0.15, linewidth=0)
                ax.plot(epochs, mean, style, color=spec["color"], linewidth=2,
                        label=spec["label"])
        axes[0, col].set_title(panel_title, color=ink, fontsize=11, loc="left")
        axes[1, col].set_xlabel(cfg["xlabel"], color=ink2)
        # one legend per column, below the plots so it never covers a curve
        handles, labels = axes[0, col].get_legend_handles_labels()
        axes[1, col].legend(handles, labels, frameon=False, fontsize=9,
                            labelcolor=ink2, ncol=2, loc="upper center",
                            bbox_to_anchor=(0.5, -0.2))

    axes[0, 0].set_ylabel("quantization error (log scale)", color=ink2)
    axes[1, 0].set_ylabel("dead nodes (%)", color=ink2)
    for ax in axes.ravel():
        ax.grid(True, color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=ink2, labelsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(axis)
        if scenario == "C":
            ax.axvline(SHIFT_EPOCH - 0.5, color=axis, linewidth=1)
    for ax in axes[0]:
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(LogLocator(subs=(1.0, 2.0, 3.0, 5.0)))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if scenario == "C":
            ax.annotate("shift", (SHIFT_EPOCH - 0.5, 1.0),
                        xycoords=("data", "axes fraction"), xytext=(4, -10),
                        textcoords="offset points", color=ink2, fontsize=9)
    for ax in axes[1]:
        ax.set_ylim(-3, 100)

    n = len(res["eval_seeds"])
    fig.suptitle(f"Scenario {cfg['title']}: mean ± 1 std over {n} seeds, "
                 f"hyperparameters selected by random search "
                 f"({res['n_trials']} trial(s) per model)",
                 color=ink, fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    path = os.path.join(out_dir, cfg["file"])
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)
    print(f"saved -> {path}")

# ---------------------------------------------------------------------- save


def save_results(all_res, out_dir):
    """Write tables.md (all tables) and results.json (curves, search log)."""
    parts = ["## Search space\n", search_space_table(), ""]
    dump = {}
    for scenario, res in all_res.items():
        cfg = SCENARIOS[scenario]
        parts += [f"## Scenario {cfg['title']}\n",
                  f"Selection criterion: {cfg['criterion_name']} "
                  f"(mean over tuning seeds {res['tune_seeds']}); "
                  f"evaluation seeds {res['eval_seeds']}.\n",
                  scenario_table(res), ""]
        parts += sensitivity_sections(res)
        dump[scenario] = dict(
            eval_seeds=res["eval_seeds"], tune_seeds=res["tune_seeds"],
            n_trials=res["n_trials"], search=res["search"],
            models={name: dict(params=m["params"],
                               qe=m["qe"].tolist(), dead=m["dead"].tolist())
                    for name, m in res["models"].items()})
    with open(os.path.join(out_dir, "tables.md"), "w", encoding="utf-8",
              newline="\n") as f:
        f.write("\n".join(parts))
    with open(os.path.join(out_dir, "results.json"), "w", encoding="utf-8",
              newline="\n") as f:
        json.dump(dict(search_space=SEARCH_SPACE, scenarios=dump), f)
    print(f"saved -> {os.path.join(out_dir, 'tables.md')}, "
          f"{os.path.join(out_dir, 'results.json')}")


def load_results(out_dir):
    """Read results.json back into the structure run_scenario() returns."""
    with open(os.path.join(out_dir, "results.json"), encoding="utf-8") as f:
        dump = json.load(f)["scenarios"]
    all_res = {}
    for scenario, d in dump.items():
        models = {name: dict(params=m["params"], qe=np.array(m["qe"]),
                             dead=np.array(m["dead"]))
                  for name, m in d["models"].items()}
        all_res[scenario] = dict(scenario=scenario, models=models,
                                 search=d["search"], eval_seeds=d["eval_seeds"],
                                 tune_seeds=d["tune_seeds"], n_trials=d["n_trials"])
    return all_res
