# DHS-SOM: when do dead units need a recovery mechanism, and what makes one work?

This repository started as a NumPy implementation of **DHS-SOM** (Dynamic Hebbian
Scheduling Self-Organizing Map), a Kohonen SOM extension that pulls non-winning
nodes toward the data in order to rescue *dead neurons* — nodes that never win the
winner-takes-all (WTA) competition and therefore never receive a weight update.

The experiments showed that the original rule is not competitive (a data-driven
initialization does better with no extra mechanism), so the project now asks a
narrower and more useful question:

> **When does competitive learning need a dead-unit recovery mechanism at all, and
> which design elements — the signal that detects an idle unit, and the place the
> unit is sent to — make such a mechanism work?**

To answer it, DHS-SOM and a win-frequency-gated variant (`AdaptiveDHSSOM`) are
compared, under one protocol (same search budget, same seeds), with data-driven
initialization (Forgy, k-means++), batch k-means, and re-implementations of four
recovery mechanisms from the literature: conscience learning (DeSieno 1988),
frequency-sensitive competitive learning (Ahalt et al. 1990), neural gas
(Martinetz et al. 1993) and growing neural gas with utility (Fritzke 1995, 1997).

## What the experiments show (short version)

All numbers are produced by `python experiments.py` (10 evaluation seeds, mean ± std
in the tables below).

1. **Stationary data: no recovery mechanism is needed, initialization is.** With
   Forgy or k-means++ initialization a plain SOM has 0% dead nodes (final QE
   0.0322 / 0.0318). The best recovery mechanisms (GNG-U 0.0307, adaptive variant
   0.0308–0.0309) improve on that by 3–5%, and only when tuned: with a poorly
   chosen gate the adaptive variant is up to 15% *worse* than the plain SOM.
2. **Shift onto new, separate clusters: a recovery mechanism is required, and
   most of them fail.** After an abrupt shift every model without recovery keeps
   about 4 live nodes out of 36 (81–89% dead), whatever its initialization. FSCL does not recover either,
   conscience learning and neural gas recover partially, and only two mechanisms
   return to 0% dead at the error of an oracle that re-seeds k-means at the shift
   (0.0241): the adaptive variant (0.0238) and GNG-U (0.0241).
3. **What makes recovery work is where the idle unit is sent.** Mechanisms that
   move an idle unit *onto data that is currently badly represented* succeed (GNG-U:
   next to the unit with the largest error; adaptive variant: onto a current
   sample). Mechanisms that only make idle units more likely to win (conscience,
   FSCL) cannot bring back units that are far from the data, and a pull toward
   every sample (original DHS-SOM) parks idle units at the data mean.
4. **The original DHS-SOM rule is not useful in any tested condition.** It never
   beats a plain SOM with Forgy initialization, it does not recover from the shift
   (with or without decay of the pull), and with a good initialization the pull
   makes results slightly worse.
5. **The adaptive variant works best as plain re-seeding.** Its error decreases
   with the pull coefficient and is lowest at `phi = 1`, where a starved node jumps
   onto the current sample. That is online re-seeding of dead codebook entries, a
   known technique, not a gentle Hebbian pull. It reaches the same final error as
   GNG-U; it recovers faster after a shift and its defaults work there, while
   GNG-U is slightly better on stationary data.
6. **With a real SOM neighborhood none of this helps.** At `sigma0 = 3` the lattice
   already keeps units from being stranded, and no mechanism lowers the
   quantization error without damaging the topology: the re-seeding configuration
   that wins in the WTA regime raises the topographic error from under 1% to over
   90%.
7. **The dead-unit problem needs disjoint support; on overlapping and real data
   it largely disappears** (scenarios F–L). A gradual shift between separate
   clusters kills as many units as an abrupt one (89%), and the same two
   mechanisms recover. But when the new data overlaps the old — overlapping
   clusters, or the two halves of a photograph as colors or as 16-D patches — a
   shift kills 18%, 4% and 1% of the units, and the adaptive variant gains 13%, 8%
   and nothing over the plain SOM. On stationary overlapping or real data no
   mechanism beats a plain SOM with k-means++ seeding by more than 1%. On the
   image data the best model is neural gas, which does not detect dead units at
   all: it updates every unit on every sample.
8. **Where few units die, soft competition is what helps, for two separable
   reasons** (part N, an ablation of neural gas). Its *annealing* (a wide range
   early) makes the result independent of the initialization; on stationary
   image data that is the whole gain, and it is no larger than what k-means++
   seeding gives a plain SOM (within about 1%). Its *residual softness* (a range
   of about 0.3–1 late in training, so that the second-nearest unit still takes
   a few percent to a third of the winner's step) is what follows a shift: with
   a hard end neural gas recovers nothing in C and G, while a constant soft
   range without any annealing comes within 2% of neural gas in six of seven
   scenarios. Soft competition and re-seeding fix different problems, and
   combining them is robust: neural gas plus the gate of the adaptive variant
   is within 4% of the best tunable model on all seven scenarios of part N; the
   only other model that stays within 5% is GNG-U (3%).

## Background

### Dead units and online k-means

The original experiment uses `sigma0 = 0.8`, so the neighborhood contains only the
winner and the standard SOM update is

```
w_bmu += alpha(p) * (x - w_bmu)
```

This is online (MacQueen-style) k-means with `k = n_nodes` and a decaying step
size; the lattice plays no role. A dead neuron is an empty cluster. Dead units
shrink the effective codebook, so the same input space is quantized by fewer
prototypes (DeSieno 1988; Ahalt et al. 1990). Scenarios A, B and C keep this
strict-WTA regime; scenarios D and E use a real lattice neighborhood.

### Recovery mechanisms compared

Every mechanism answers two questions: how is an under-used unit detected, and
what happens to it.

| method | signal | action | where an idle unit ends up |
|---|---|---|---|
| SOM neighborhood (`sigma0 = 3`) | none (lattice position) | lattice neighbors of the winner are updated | between the clusters of its lattice neighbors |
| DHS-SOM | none (every non-winner, epoch schedule) | pull by `phi(p)` toward the sample | the mean of the data |
| Conscience (DeSieno 1988) | win-frequency EMA | bias added to the competition | unchanged until it wins |
| FSCL (Ahalt et al. 1990) | win count | distortion multiplied by the count | unchanged until it wins |
| Neural gas (Martinetz et al. 1993) | distance rank | every unit is updated, weighted by rank | wherever the annealed ranking leaves it |
| GNG-U (Fritzke 1995, 1997) | utility (error increase if the unit were removed) | remove the least useful unit, insert a new one | next to the unit with the largest error |
| `AdaptiveDHSSOM` | win-frequency EMA below a floor | pull by `phi` toward the sample | `nearest`: near the samples it is closest to; `phi = 1`: on a current sample |

## Methods

### DHS-SOM (original rule)

The standard SOM update is decoupled into two branches via condition-based gating:

```
dw_j(p) = alpha(p) * h_j(p) * (x - w_j)   if j in Lambda(p)     (competitive)
dw_j(p) = phi(p)          * (x - w_j)     if j not in Lambda(p) (Hebbian pull)
```

with `phi(p) = phi0 / (1 + gamma * p)` and `phi(p) << alpha(p)`. Two properties of
this rule explain its results:

- every node outside `Lambda` is pulled on every sample, *including nodes that are
  alive and well placed*;
- each of them is pulled toward every sample, i.e. toward the running **mean** of
  the data, which for multi-modal data is usually a place with no data.

### AdaptiveDHSSOM (win-frequency-gated pull)

`AdaptiveDHSSOM` replaces the epoch schedule by a per-node, state-dependent gate:

```
f_j <- (1 - beta) * f_j + beta * [j == BMU]      win-frequency EMA, f_j(0) = 1/N
j is starved  iff  f_j < theta / N
dw_j = phi * (x - w_j)   for starved nodes outside Lambda (see pull modes)
```

The competitive branch is exactly the standard SOM.

- `pull="nearest"` (default): per sample only the starved node closest to `x` is
  pulled, so starved nodes spread over different regions.
- `pull="all"`: every starved node is pulled (the literal "DHS pull, gated by win
  frequency"); kept as an ablation.

Defaults: `phi = 0.5`, `beta = 1 / (5 N)`, `theta = 0.1`.

Relation to conscience learning (DeSieno 1988): both keep an EMA of each node's win
frequency. Conscience uses it as a *bias on the competition*; here it is a *binary
gate on an auxiliary update*, and the nearest node always wins. With
`pull="nearest"` and `phi = 1` the starved node jumps onto the current sample, i.e.
the method is online re-seeding of dead codebook entries, as used for example for
the codebooks of vector-quantized autoencoders (Dhariwal et al. 2020; Zeghidour et
al. 2021).

### Literature baselines

`baselines.py` contains re-implementations written from the published
descriptions, not ports of reference code; each docstring states the exact rule
and its simplifications. The ones that matter for reading the results:

- **Conscience**: the win-frequency estimate follows the unbiased nearest unit; the
  biased winner learns.
- **FSCL**: counts start at 1 and are never reset or decayed.
- **Neural gas**: the neighborhood range decays exponentially over the 30 epochs
  (`lam0 -> lam_end`), like the step size.
- **GNG-U**: starts from two units and grows to at most `n_nodes = 36` units
  (instead of growing until a stopping criterion); the utility check runs once per
  insertion interval. It ignores the initialization scheme, and capacity that is
  not yet used counts as dead.

## Files

| file | description |
|---|---|
| `som.py` | Standard Kohonen SOM (NumPy); `init` = `random`, `far`, `forgy`, `kmeans++`; QE, dead ratio, topographic error; RGB color data |
| `dhs_som.py` | `DHSSOM` (original rule) and `AdaptiveDHSSOM` (win-frequency-gated pull) |
| `kmeans.py` | `BatchKMeans` — Lloyd's algorithm with `k = n_nodes`, same interface |
| `baselines.py` | `ConscienceSOM`, `FSCLSOM`, `NeuralGas`, `GNGU` |
| `ablations.py` | `ConstantRankSOM`, `NeuralGasReseed` — ablation models of part N |
| `scenarios.py` | Scenarios A–L, random search, multi-seed evaluation, sensitivity sweeps, part N, tables, figures |
| `experiments.py` | Entry point: original single-seed comparison + all scenarios + sweeps + part N |
| `results/` | Output of `experiments.py`: `tables.md`, `results.json`, `*.png` |

## Run

```bash
python experiments.py                 # everything: original comparison, scenarios A-L, sweeps, part N
python experiments.py --only legacy   # original single-seed comparison -> comparison.png
python experiments.py --only C        # a single scenario (A ... L)
python experiments.py --only F G S    # several parts; S = sensitivity sweeps of the
                                      # scenarios named with it (of all scenarios if alone)
python experiments.py --only N        # part N (neural gas ablation), on top of the scenario
                                      # results already in results/results.json
python experiments.py --replot        # rebuild tables/figures from results/results.json
python som.py                         # baseline demo (10x10 grid, RGB color data)
```

Requires Python 3.10+, `numpy`, `matplotlib` (no other dependencies). With
`--only`, the parts that are run replace their entries in `results/results.json`
and everything else is kept. The full run trains about 15,700 models; the
committed results took about 160 minutes on a 4-core laptop (A–E with their
sweeps: 61 minutes, F–L with their sweeps: 39 minutes, part N: 61 minutes while
a second job was using the same CPU). It is deterministic and
independent of `--jobs`. Scenarios I–L read the photograph that ships with
matplotlib (`sample_data/grace_hopper.jpg`); their numbers depend on that file
and on its JPEG decoding. `--trials` and `--seeds` shrink the
search budget and the number of evaluation seeds for a quick look (the committed
results use the defaults).

## Original experiment (single seed)

Dead neurons are induced deliberately:

- **Mis-initialization** (`init="far"`): 30% of nodes start far outside the data range.
- **Strict WTA regime** (`sigma0=0.8`): only the winner is updated — the classic
  setting of DeSieno (1988) / Ahalt et al. (1990).

6x6 grid, 640 samples (8 noisy RGB color clusters), 30 epochs, model seed 42,
data seed 0, `alpha0=0.5`; DHS-SOM with `phi0=5e-4`, `gamma=0.5`:

| model | init | final QE | dead neurons |
|---|---|---|---|
| Standard SOM | far | 0.0545 | 77.8% |
| DHS-SOM | far | 0.0491 | 50.0% |
| Standard SOM | random | 0.0541 | 75.0% |
| Standard SOM | forgy | 0.0338 | 0.0% |
| Standard SOM | kmeans++ | 0.0318 | 0.0% |

The first two rows are the originally reported result and are still reproduced
exactly. The last three rows use the same seed, data and update rule and change
only the initialization of the standard SOM.

![comparison](comparison.png)

Where the nodes end up in this run (printed by `experiments.py --only legacy`):

- Standard SOM: one live node per cluster (8 alive); 18 dead nodes inside the data
  range and the 10 far nodes still outside it.
- DHS-SOM: all 10 far nodes were brought in, and **all 10 ended in the same
  cluster** (near white, which then holds 11 of the 18 live nodes). Near white
  (0.9, 0.9, 0.9) lies on the straight path from the far corner to the data mean,
  which is where the pull drags them. The 18 dead nodes that started inside the
  data range were *not* rescued: they sit at a mean distance of 0.060 from the
  data mean (0.416 for the standard SOM), a region without data.

So the 77.8% -> 50.0% improvement is the 10 far nodes being captured by one
cluster on their way to the mean; it depends on that geometry. Note also that
uniform random initialization leaves 75.0% of the nodes dead: the cause is nodes
placed where there is no data, not "far" initialization as such.

## Scenario experiments

### Protocol

6x6 grid, 30 epochs of 640 samples, 8 color clusters with noise 0.05,
`far_ratio=0.3`.

| scenario | regime | data | initialization may use | metrics computed on |
|---|---|---|---|---|
| **A. Static** | WTA (`sigma0=0.8`) | one fixed dataset of 8 clusters | the whole dataset | the dataset |
| **B. Streaming** | WTA | single pass, 30 blocks of 640 fresh i.i.d. samples | the first 64 samples | a held-out test set of 2,000 samples |
| **C. Shift** | WTA | epochs 0–14: 4 of the 8 clusters; epochs 15–29: the other 4. The 4/4 split is drawn at random per seed | the first-phase data | the data of the current phase |
| **D. Neighborhood, static** | lattice (`sigma0=3`, decaying to 1) | as A | as A | as A |
| **E. Neighborhood, shift** | lattice | as C | as C | as C |
| **F. Overlap, static** | WTA | as A with cluster std 0.25 instead of 0.05 (not clipped to the unit cube) | as A | as A |
| **G. Overlap, shift** | WTA | as C with cluster std 0.25 | as C | as C |
| **H. Gradual shift** | WTA | the 4/4 split of C, cross-faded: the share of the new clusters grows by 10% per epoch from epoch 10 and is 100% from epoch 19; fresh block every epoch | the first block | a separate block from the mixture of the current epoch |
| **I. Image colors, stream** | WTA | as B, samples are RGB pixels of a 600×512 photograph | the first 64 samples | 2,000 held-out pixels |
| **J. Image colors, shift** | WTA | pixels of one half (top or bottom, order drawn per seed) for epochs 0–14, of the other half for epochs 15–29 | the first 64 samples | 2,000 held-out pixels of the current half |
| **K. Image patches, stream** | WTA | as I with 4×4 grayscale patches (16-D) | as I | as I |
| **L. Image patches, shift** | WTA | as J with 4×4 grayscale patches | as J | as J |

- **Models, WTA regime (A, B, C)**: standard SOM × {random, far, forgy, kmeans++};
  DHS-SOM, `AdaptiveDHSSOM` (both pull modes), conscience, FSCL and neural gas ×
  {far, forgy}; GNG-U; batch k-means (k-means++ seeding, one Lloyd iteration per
  epoch on that epoch's data). References: a SOM with a real lattice neighborhood
  (`sigma0=3`); for C only, DHS-SOM with `gamma=0` (a pull that never decays) and
  batch k-means re-seeded on the new data at the shift (an oracle that knows when
  the shift happens).
- **Models, generalization (F–L)**: the models with a data-driven initialization
  only — SOM × {forgy, kmeans++}, DHS-SOM, `AdaptiveDHSSOM` (both pull modes),
  conscience, FSCL and neural gas with Forgy initialization, GNG-U, batch k-means,
  the SOM with `sigma0=3`, and for the abrupt shifts (G, J, L) the oracle
  re-initialization.
- **Models, neighborhood regime (D, E)**: SOM, DHS-SOM, `AdaptiveDHSSOM` (both pull
  modes) and conscience × {random, forgy}, all with `sigma0=3`. FSCL, neural gas
  and GNG-U are left out: they have no lattice whose ordering could be measured.
- **Search**: every model gets the same budget, 16 random-search trials per
  scenario (trial 0 = its defaults, 15 log-uniform draws), scored on tuning seeds
  100–102. Models that share a hyperparameter are tried on the same values of it.
  Batch k-means has nothing to tune. `sigma0` is part of the regime and not tuned.
- **Selection criterion**: final QE (A, D, F), final test QE (B, I, K), mean QE
  over the post-shift epochs 15–29 (C, E, G, J, L), mean QE over epochs 10–29 (H). Topographic error is reported but never used for
  selection.
- **Evaluation**: the selected configuration is run on seeds 0–9, disjoint from
  the tuning seeds; tables report mean ± std over these 10 seeds. A seed fixes the
  data and the model RNG, so comparisons across models are paired.
- **Metrics**: QE = mean distance sample → BMU. dead = fraction of nodes that are
  the BMU of no evaluation sample. TE (topographic error, Kiviluoto 1996) =
  fraction of samples whose two nearest nodes are not neighbors on the lattice
  (8-neighborhood); only meaningful in the neighborhood regime.
- **Sensitivity sweeps**: around the selected configuration of the adaptive
  variant, `phi`, `beta` and `theta` are varied one at a time on the evaluation
  seeds of the WTA scenarios (A, B, C, F–L).
- **Part N (ablation of neural gas)**: five variants of neural gas (described in
  section N) go through the same search and evaluation on the scenarios with a
  shift and on the image data (C, G, H, I–L), and the neighborhood range of
  neural gas is swept one value at a time. Part N adds one metric, the
  **effective number of units**: exp(entropy) of the shares of the evaluation
  samples per unit. It is 36 for a uniformly used codebook and drops when units
  are alive but hardly used, which the dead ratio does not show.

Search ranges (log-uniform):

<!-- SEARCH_SPACE:begin -->
| hyperparameter | range (log-uniform) | used by |
|---|---|---|
| `alpha0` | [0.05, 1] | SOM-type models, neural gas |
| `phi0` | [1e-05, 0.1] | DHS-SOM |
| `gamma` | [0.05, 5] | DHS-SOM |
| `phi` | [0.001, 1] | Adaptive |
| `beta` | [0.000556, 0.0278] | Adaptive, Conscience |
| `theta` | [0.01, 0.5] | Adaptive |
| `bias` | [0.1, 1e+03] | Conscience |
| `lam0` | [1, 18] | Neural gas |
| `lam_end` | [0.01, 1] | Neural gas |
| `lam_c` | [0.05, 5] | Rank-soft constant (part N) |
| `eps_b` | [0.01, 0.5] | GNG-U |
| `eps_n` | [0.0001, 0.05] | GNG-U |
| `a_max` | [10, 200] | GNG-U |
| `lam` | [20, 500] | GNG-U |
| `k` | [1, 300] | GNG-U |
<!-- SEARCH_SPACE:end -->

The complete search log (score of every trial) is in `results/results.json`;
`results/tables.md` adds, per scenario, a summary of how much each model depends
on tuning and the log sorted by pull strength.

### A. Static

<!-- TABLE_A:begin -->
| model | final QE | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|
| GNG-U | 0.0307 ± 0.0007 | 0.0 ± 0.0 | 10 | eps_b=0.0877, eps_n=0.000125, a_max=56.4, lam=38.8, k=7.88 |
| Adaptive-all far | 0.0308 ± 0.0007 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all forgy | 0.0308 ± 0.0006 | 0.0 ± 0.0 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest forgy | 0.0309 ± 0.0006 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest far | 0.0309 ± 0.0007 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| FSCL forgy | 0.0317 ± 0.0010 | 0.0 ± 0.0 | 10 | alpha0=0.181 |
| SOM kmeans++ | 0.0318 ± 0.0008 | 0.0 ± 0.0 | 8 | alpha0=0.226 |
| Neural gas forgy | 0.0320 ± 0.0006 | 10.8 ± 1.5 | 5 | alpha0=0.257, lam0=1.74, lam_end=0.244 |
| SOM forgy | 0.0322 ± 0.0010 | 0.0 ± 0.0 | - | alpha0=0.181 |
| Neural gas far | 0.0324 ± 0.0006 | 12.5 ± 1.4 | 3 | alpha0=0.173, lam0=12.9, lam_end=0.0195 |
| Batch k-means kmeans++ | 0.0325 ± 0.0007 | 0.0 ± 0.0 | 5 | - |
| Conscience forgy | 0.0327 ± 0.0008 | 0.0 ± 0.0 | 0 | alpha0=0.173, bias=0.102, beta=0.000599 |
| DHS-SOM forgy | 0.0331 ± 0.0011 | 0.0 ± 0.0 | 0 | alpha0=0.413, phi0=1.77e-05, gamma=0.0512 |
| FSCL far | 0.0364 ± 0.0011 | 28.1 ± 0.8 | 0 | alpha0=0.0629 |
| Conscience far | 0.0440 ± 0.0009 | 32.8 ± 1.1 | 0 | alpha0=0.413, bias=39.9, beta=0.00221 |
| SOM random (sigma0=3) | 0.0469 ± 0.0013 | 41.4 ± 3.8 | 0 | alpha0=0.302 |
| DHS-SOM far | 0.0503 ± 0.0007 | 49.7 ± 0.8 | 0 | alpha0=0.522, phi0=0.00134, gamma=2.55 |
| SOM random | 0.0520 ± 0.0015 | 73.1 ± 3.9 | 0 | alpha0=0.125 |
| SOM far | 0.0549 ± 0.0020 | 72.8 ± 4.1 | 0 | alpha0=0.657 |
<!-- TABLE_A:end -->

![scenario A](results/scenario_A_static.png)
![scenario A, literature baselines](results/scenario_A_static_baselines.png)

- **Initialization is enough.** SOM (forgy) and SOM (kmeans++) have no dead nodes
  and reach 0.0322 / 0.0318. DHS-SOM (far) is at 0.0503 with 49.7% dead, worse than
  SOM (forgy) on all 10 seeds; it only improves on the standard SOM with the same
  far initialization (0.0549).
- **With a good initialization the DHS pull is harmful.** For DHS-SOM (forgy) the
  search picks a negligible pull (`phi0 = 1.8e-5`), and the result is still worse
  than SOM (forgy) on 10/10 seeds.
- **Starting from the far initialization, only the adaptive variant brings all
  nodes back** (0% dead, 0.0308–0.0309); GNG-U, which ignores the initialization,
  also ends with no dead units (0.0307). Conscience and FSCL leave exactly the 10
  far nodes dead on every seed (32.8% and 28.1% dead in total): a bias or a count
  can only help a unit that is close enough to win at some point, and the far
  nodes are not. Neural gas brings the far nodes in but leaves 11–13% of the nodes
  dead once its neighborhood range has annealed.
- **The gain over a good initialization is small.** GNG-U and the adaptive variant
  are 3–5% below SOM (kmeans++) / SOM (forgy); FSCL (forgy) is 1.6% below SOM
  (forgy). GNG-U and the adaptive variant are tied (GNG-U is better than
  `Adaptive-nearest forgy` on 7 of 10 seeds, by 0.6% on average).
- **The gain depends on tuning.** Only 1 of the 16 trials of `Adaptive-nearest
  forgy` beats the best trial of SOM (forgy), and its defaults score the same as
  the SOM's defaults (0.0325 on the tuning seeds). GNG-U with its defaults scores
  0.0614, and 1 of its 16 trials beats SOM (forgy). FSCL (forgy), which has
  nothing to tune but the step size, beats it in 10 of 16 trials.

### B. Streaming

<!-- TABLE_B:begin -->
| model | final test QE | mean test QE over stream | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|
| GNG-U | 0.0331 ± 0.0005 | 0.0377 ± 0.0007 | 0.0 ± 0.0 | 9 | eps_b=0.0397, eps_n=0.000225, a_max=10.7, lam=37.7, k=25.4 |
| Adaptive-nearest far | 0.0335 ± 0.0006 | 0.0342 ± 0.0003 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest forgy | 0.0336 ± 0.0005 | 0.0341 ± 0.0004 | 0.3 ± 0.8 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all far | 0.0336 ± 0.0004 | 0.0351 ± 0.0006 | 0.0 ± 0.0 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all forgy | 0.0337 ± 0.0007 | 0.0341 ± 0.0004 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Neural gas forgy | 0.0345 ± 0.0005 | 0.0870 ± 0.0013 | 11.1 ± 0.0 | 7 | alpha0=0.173, lam0=12.9, lam_end=0.0195 |
| FSCL forgy | 0.0345 ± 0.0008 | 0.0349 ± 0.0008 | 0.0 ± 0.0 | 8 | alpha0=0.173 |
| Neural gas far | 0.0347 ± 0.0005 | 0.0876 ± 0.0008 | 11.9 ± 1.3 | 6 | alpha0=0.173, lam0=12.9, lam_end=0.0195 |
| SOM forgy | 0.0350 ± 0.0009 | 0.0354 ± 0.0009 | 0.0 ± 0.0 | - | alpha0=0.0513 |
| SOM kmeans++ | 0.0350 ± 0.0008 | 0.0355 ± 0.0008 | 0.0 ± 0.0 | 5 | alpha0=0.125 |
| Batch k-means kmeans++ | 0.0353 ± 0.0007 | 0.0355 ± 0.0007 | 0.6 ± 1.1 | 5 | - |
| Conscience forgy | 0.0355 ± 0.0009 | 0.0358 ± 0.0008 | 0.0 ± 0.0 | 2 | alpha0=0.173, bias=0.102, beta=0.000599 |
| DHS-SOM forgy | 0.0362 ± 0.0013 | 0.0372 ± 0.0011 | 1.1 ± 1.8 | 0 | alpha0=0.0513, phi0=5.18e-05, gamma=1.5 |
| FSCL far | 0.0386 ± 0.0005 | 0.0416 ± 0.0006 | 28.1 ± 0.8 | 0 | alpha0=0.0513 |
| Conscience far | 0.0438 ± 0.0008 | 0.0461 ± 0.0007 | 27.8 ± 0.0 | 0 | alpha0=0.5, bias=10, beta=0.0001 |
| SOM random (sigma0=3) | 0.0482 ± 0.0008 | 0.1315 ± 0.0038 | 36.4 ± 4.6 | 0 | alpha0=0.522 |
| DHS-SOM far | 0.0509 ± 0.0010 | 0.0559 ± 0.0010 | 49.4 ± 1.7 | 0 | alpha0=0.5, phi0=0.0005, gamma=0.5 |
| SOM random | 0.0517 ± 0.0013 | 0.0532 ± 0.0010 | 68.6 ± 5.3 | 0 | alpha0=0.173 |
| SOM far | 0.0524 ± 0.0017 | 0.0548 ± 0.0014 | 68.9 ± 4.6 | 0 | alpha0=0.413 |
<!-- TABLE_B:end -->

![scenario B](results/scenario_B_streaming.png)
![scenario B, literature baselines](results/scenario_B_streaming_baselines.png)

- A 64-sample warm-up chunk is enough for Forgy / k-means++: SOM (forgy) and SOM
  (kmeans++) reach 0.0350 with no dead nodes, far ahead of DHS-SOM (far) at 0.0509
  with 49.4% dead. DHS-SOM (forgy) is again slightly worse than SOM (forgy) (0.0362,
  worse on 10/10 seeds).
- GNG-U has the lowest final error (0.0331), the adaptive variant follows
  (0.0335–0.0337), both about 4–5% below SOM (forgy). Over the whole stream the
  order is reversed: GNG-U has to grow from two units, so its mean test error
  over the stream is 0.0377 against 0.0341–0.0351 for the adaptive variant and
  0.0354 for SOM (forgy). Neural gas is far behind on that measure (0.087) because
  it anneals over the whole run.
- As in A, conscience and FSCL do not recover the far nodes (27.8% / 28.1% dead).

Not being able to see the data in advance is therefore *not* by itself a condition
that calls for a recovery mechanism, as long as the stream is stationary and a
small chunk can be buffered for initialization.

### C. Distribution shift

<!-- TABLE_C:begin -->
| model | post-shift mean QE (15..29) | QE @14 (pre-shift) | QE @15 | final QE (@29) | dead % @14 | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|---|---|---|
| Adaptive-nearest forgy | 0.0238 ± 0.0043 | 0.0241 ± 0.0041 | 0.0270 ± 0.0046 | 0.0233 ± 0.0042 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest far | 0.0238 ± 0.0042 | 0.0240 ± 0.0039 | 0.0271 ± 0.0047 | 0.0233 ± 0.0042 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Batch k-means kmeans++ (oracle re-init) | 0.0241 ± 0.0044 | 0.0245 ± 0.0042 | 0.0254 ± 0.0048 | 0.0239 ± 0.0043 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | - |
| GNG-U | 0.0241 ± 0.0042 | 0.0240 ± 0.0040 | 0.0318 ± 0.0039 | 0.0232 ± 0.0044 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | eps_b=0.203, eps_n=0.00812, a_max=12.4, lam=23.9, k=22.2 |
| Adaptive-all forgy | 0.0244 ± 0.0043 | 0.0239 ± 0.0040 | 0.0320 ± 0.0051 | 0.0234 ± 0.0042 | 0.3 ± 0.8 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all far | 0.0246 ± 0.0044 | 0.0241 ± 0.0041 | 0.0330 ± 0.0053 | 0.0233 ± 0.0042 | 0.3 ± 0.8 | 0.3 ± 0.8 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Neural gas forgy | 0.0285 ± 0.0045 | 0.0389 ± 0.0043 | 0.0389 ± 0.0049 | 0.0247 ± 0.0044 | 18.6 ± 4.7 | 10.3 ± 1.3 | 10 | alpha0=0.413, lam0=14.2, lam_end=0.458 |
| Neural gas far | 0.0285 ± 0.0043 | 0.0387 ± 0.0040 | 0.0380 ± 0.0046 | 0.0247 ± 0.0043 | 18.3 ± 3.1 | 10.8 ± 1.9 | 10 | alpha0=0.413, lam0=14.2, lam_end=0.458 |
| Conscience forgy | 0.0289 ± 0.0048 | 0.0287 ± 0.0045 | 0.0319 ± 0.0053 | 0.0283 ± 0.0046 | 0.6 ± 1.1 | 0.8 ± 1.3 | 10 | alpha0=0.959, bias=86.8, beta=0.0109 |
| Conscience far | 0.0325 ± 0.0053 | 0.0316 ± 0.0048 | 0.0355 ± 0.0053 | 0.0319 ± 0.0052 | 28.9 ± 1.4 | 30.6 ± 1.2 | 10 | alpha0=0.959, bias=86.8, beta=0.0109 |
| SOM random (sigma0=3) | 0.0372 ± 0.0052 | 0.0430 ± 0.0049 | 0.0430 ± 0.0057 | 0.0337 ± 0.0048 | 29.4 ± 2.2 | 29.2 ± 3.1 | 10 | alpha0=0.226 |
| Batch k-means kmeans++ | 0.0490 ± 0.0054 | 0.0245 ± 0.0042 | 0.0709 ± 0.0432 | 0.0473 ± 0.0063 | 0.0 ± 0.0 | 80.8 ± 5.2 | 9 | - |
| FSCL far | 0.0507 ± 0.0057 | 0.0301 ± 0.0050 | 0.0579 ± 0.0078 | 0.0446 ± 0.0047 | 27.8 ± 0.0 | 74.2 ± 2.2 | 10 | alpha0=0.657 |
| SOM random | 0.0526 ± 0.0055 | 0.0526 ± 0.0053 | 0.0535 ± 0.0058 | 0.0522 ± 0.0056 | 86.1 ± 2.5 | 86.9 ± 2.8 | 3 | alpha0=0.125 |
| SOM far | 0.0529 ± 0.0056 | 0.0531 ± 0.0061 | 0.0533 ± 0.0058 | 0.0524 ± 0.0056 | 86.9 ± 2.2 | 87.5 ± 1.9 | 2 | alpha0=0.125 |
| SOM kmeans++ | 0.0530 ± 0.0059 | 0.0246 ± 0.0042 | 0.0538 ± 0.0058 | 0.0528 ± 0.0059 | 0.0 ± 0.0 | 88.9 ± 0.0 | 7 | alpha0=0.0513 |
| SOM forgy | 0.0530 ± 0.0059 | 0.0245 ± 0.0043 | 0.0539 ± 0.0058 | 0.0528 ± 0.0059 | 0.0 ± 0.0 | 88.9 ± 0.0 | - | alpha0=0.0513 |
| DHS-SOM forgy | 0.0530 ± 0.0059 | 0.0258 ± 0.0040 | 0.0539 ± 0.0058 | 0.0528 ± 0.0059 | 0.8 ± 1.3 | 88.9 ± 0.0 | 0 | alpha0=0.0513, phi0=5.18e-05, gamma=1.5 |
| DHS-SOM forgy (gamma=0) | 0.0534 ± 0.0059 | 0.0316 ± 0.0031 | 0.0537 ± 0.0058 | 0.0534 ± 0.0058 | 19.2 ± 9.3 | 88.9 ± 0.0 | 0 | alpha0=0.0637, phi0=2.42e-05 |
| DHS-SOM far | 0.0535 ± 0.0053 | 0.0518 ± 0.0069 | 0.0546 ± 0.0062 | 0.0523 ± 0.0051 | 76.1 ± 11.6 | 81.9 ± 10.7 | 3 | alpha0=0.522, phi0=0.00134, gamma=2.55 |
| DHS-SOM far (gamma=0) | 0.0549 ± 0.0057 | 0.0534 ± 0.0058 | 0.0754 ± 0.0634 | 0.0534 ± 0.0058 | 87.5 ± 1.9 | 88.9 ± 0.0 | 0 | alpha0=0.0637, phi0=2.42e-05 |
| FSCL forgy | 0.0556 ± 0.0072 | 0.0238 ± 0.0041 | 0.0933 ± 0.0533 | 0.0527 ± 0.0059 | 0.0 ± 0.0 | 88.6 ± 0.8 | 1 | alpha0=0.0629 |
<!-- TABLE_C:end -->

![scenario C](results/scenario_C_shift.png)
![scenario C, literature baselines](results/scenario_C_shift_baselines.png)

- **Initialization stops mattering.** Before the shift SOM (forgy) and SOM
  (kmeans++) are at 0% dead; after it they are at 88.9% dead on every seed: each
  new cluster is taken by the single nearest old node, and the other 32 nodes
  never win again. Batch k-means that simply continues Lloyd iterations has the
  same problem (80.8% dead).
- **DHS-SOM does not recover**, and the decay of `phi(p)` is not the reason: with
  `gamma=0` the pull never decays, yet no trial of the search improves on the
  standard SOM. A pull toward every sample moves the idle nodes to the mean of the
  four new clusters, where they still win nothing, and a strong pull damages the
  live nodes on top.
- **FSCL does not recover.** FSCL (forgy) is the worst model of the table (0.0556,
  88.6% dead). All units have similar counts at the shift, so the units left behind
  have no advantage until the counts of the new winners have grown by the ratio of
  the squared distances, which does not happen within 15 epochs.
- **Conscience and neural gas recover partially.** Conscience (forgy) returns to
  0.8% dead, but the bias that achieves this (86.8) costs quantization quality:
  0.0289 after the shift and 0.0287 before it, where SOM (forgy) has 0.0245.
  Conscience (far) never recovers its far nodes (30.6% dead). Neural gas reaches
  0.0285 with a neighborhood range that is still annealing; its final error is
  0.0247 with 10–11% dead.
- **The adaptive variant and GNG-U recover completely.** Both are back at 0% dead
  with a final error of 0.0233 / 0.0232, level with the oracle that re-seeds
  k-means at the shift (0.0239). Over the post-shift epochs `Adaptive-nearest` is
  at 0.0238, the oracle and GNG-U at 0.0241 (`Adaptive-nearest forgy` is better
  than GNG-U on 10/10 seeds and better than the oracle on 8/10). The difference to
  GNG-U is speed: in the first epoch after the shift the adaptive variant is at
  0.0270, GNG-U at 0.0318, because GNG-U relocates at most one unit per insertion
  interval. Neither needs the shift time or a good initialization.
- **Robustness to tuning.** In the search summary below (tuning seeds),
  `Adaptive-nearest` beats the best trial of SOM (forgy) in 14 of its 16 trials
  and with its defaults (0.0250). GNG-U does so in 11 of 16 trials and has the
  best median, but its worst trial diverges (0.69). `Adaptive-all` succeeds in
  only 4–6 trials.

<!-- SUMMARY_C:begin -->
| model | best | median | worst | defaults | trials better than the best SOM forgy trial |
|---|---|---|---|---|---|
| GNG-U | 0.0247 | 0.0322 | 0.6921 | 0.0300 | 11 of 16 |
| SOM random (sigma0=3) | 0.0376 | 0.0382 | 0.0402 | 0.0385 | 16 of 16 |
| Adaptive-nearest forgy | 0.0240 | 0.0387 | 0.0621 | 0.0250 | 14 of 16 |
| Adaptive-nearest far | 0.0241 | 0.0393 | 0.0553 | 0.0261 | 14 of 16 |
| Neural gas far | 0.0291 | 0.0436 | 0.0556 | 0.0473 | 13 of 16 |
| Neural gas forgy | 0.0289 | 0.0439 | 0.0554 | 0.0474 | 13 of 16 |
| FSCL far | 0.0498 | 0.0517 | 0.0546 | 0.0505 | 14 of 16 |
| Conscience far | 0.0331 | 0.0524 | 0.1054 | 0.0499 | 11 of 16 |
| SOM random | 0.0529 | 0.0533 | 0.0572 | 0.0543 | 10 of 16 |
| SOM far | 0.0532 | 0.0536 | 0.0578 | 0.0548 | 8 of 16 |
| Conscience forgy | 0.0292 | 0.0539 | 0.1133 | 0.0512 | 6 of 16 |
| FSCL forgy | 0.0537 | 0.0547 | 0.0599 | 0.0562 | 0 of 16 |
| SOM forgy | 0.0536 | 0.0549 | 0.0604 | 0.0567 | - |
| SOM kmeans++ | 0.0536 | 0.0549 | 0.0604 | 0.0567 | 0 of 16 |
| Adaptive-all forgy | 0.0244 | 0.0549 | 0.0680 | 0.0443 | 4 of 16 |
| Adaptive-all far | 0.0247 | 0.0550 | 0.1184 | 0.0429 | 6 of 16 |
| DHS-SOM forgy | 0.0537 | 0.0565 | 0.1738 | 0.0568 | 0 of 16 |
| DHS-SOM far | 0.0531 | 0.0579 | 0.1771 | 0.0536 | 3 of 16 |
| DHS-SOM forgy (gamma=0) | 0.0540 | 0.0642 | 0.6953 | 0.0578 | 0 of 16 |
| DHS-SOM far (gamma=0) | 0.0540 | 0.0754 | 0.6957 | 0.0575 | 0 of 16 |
<!-- SUMMARY_C:end -->

### Which design elements matter? (sensitivity of the adaptive variant)

One hyperparameter at a time is varied around the selected configuration
(`alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194`), on the 10 evaluation
seeds. All sweep tables are in `results/tables.md`.

![sensitivity to phi](results/sensitivity_phi.png)

Scenario C, pull coefficient `phi` (post-shift mean QE and final dead ratio):

<!-- SWEEP_C_phi:begin -->
| phi | Adaptive-nearest far | Adaptive-all far | Adaptive-nearest forgy | Adaptive-all forgy |
|---|---|---|---|---|
| 0.05 | 0.0439 ± 0.0097 (dead 56.1%) | 0.0560 ± 0.0114 (dead 88.9%) | 0.0391 ± 0.0097 (dead 32.8%) | 0.0534 ± 0.0060 (dead 88.9%) |
| 0.1 | 0.0347 ± 0.0046 (dead 34.7%) | 0.0534 ± 0.0060 (dead 88.9%) | 0.0307 ± 0.0051 (dead 12.2%) | 0.0534 ± 0.0060 (dead 88.9%) |
| 0.2 | 0.0291 ± 0.0048 (dead 25.0%) | 0.0532 ± 0.0060 (dead 88.6%) | 0.0264 ± 0.0050 (dead 4.4%) | 0.0533 ± 0.0060 (dead 88.6%) |
| 0.4 | 0.0263 ± 0.0046 (dead 15.3%) | 0.0512 ± 0.0056 (dead 85.3%) | 0.0247 ± 0.0043 (dead 3.3%) | 0.0514 ± 0.0059 (dead 85.0%) |
| 0.6 | 0.0243 ± 0.0043 (dead 2.5%) | 0.0409 ± 0.0047 (dead 62.5%) | 0.0243 ± 0.0043 (dead 2.2%) | 0.0402 ± 0.0030 (dead 60.6%) |
| 0.8 | 0.0240 ± 0.0043 (dead 1.7%) | 0.0313 ± 0.0047 (dead 29.2%) | 0.0240 ± 0.0043 (dead 1.4%) | 0.0312 ± 0.0036 (dead 29.2%) |
| 0.9 | 0.0238 ± 0.0043 (dead 0.3%) | 0.0273 ± 0.0043 (dead 7.5%) | 0.0239 ± 0.0044 (dead 0.3%) | 0.0277 ± 0.0038 (dead 10.3%) |
| 1 | 0.0237 ± 0.0043 (dead 0.0%) | 0.0245 ± 0.0043 (dead 0.0%) | 0.0238 ± 0.0044 (dead 0.0%) | 0.0244 ± 0.0044 (dead 0.3%) |
<!-- SWEEP_C_phi:end -->

- **Target: the closer to "jump onto the sample", the better.** In all three
  scenarios and for all four models the error is lowest (or tied) at `phi = 1`,
  and it decreases with `phi` over the swept range apart from differences within
  the seed-to-seed spread. There is no intermediate optimum, so nothing in these
  results supports a *gradual* pull.
- **Sending starved nodes to different places makes a partial pull usable.** With
  `pull="nearest"` the result in C is within 4% of the best for `phi >= 0.4`
  (forgy) or `phi >= 0.6` (far). With `pull="all"` — the original DHS pull behind a
  win-frequency gate — nothing short of `phi = 1` matches it, and for `phi <= 0.4`
  the result in C is the same as without any recovery (0.051–0.056, 85–89% dead).
  A gate alone does not repair the DHS rule.
- **On stationary data a partial pull is worse than no mechanism.** In A, from
  Forgy initialization, `pull="all"` with `phi <= 0.6` ends at 0.0376–0.0378 with
  33% dead nodes, where the plain SOM has 0.0322 and none: the gate flags
  low-usage but live nodes, and a pull toward every sample removes them from their
  clusters. `pull="nearest"` needs `phi >= 0.4` to match the plain SOM.
- **Gate: a slow, strict gate is safe; an eager gate hurts on stationary data.**
  The best values are `beta` = 0.1–0.2 / N and `theta` = 0.1–0.2 in all three
  scenarios. In C every swept value of `beta` and `theta` gives 0.0237–0.0293,
  far below the 0.0530 of the plain SOM, so the gate hardly matters when recovery
  is really needed. In A the most eager settings turn the gain into a loss:
  `beta = 0.5/N` gives 0.0343, `beta = 1/N` gives 0.0369 and `theta = 0.5` gives
  0.0337 (plain SOM (forgy): 0.0322), because live nodes are re-seeded.

### D. Neighborhood SOM, static

<!-- TABLE_D:begin -->
| model | final QE | final TE % | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|
| Adaptive-nearest forgy | 0.0449 ± 0.0010 | 20.5 ± 6.9 | 32.2 ± 4.3 | 8 | alpha0=0.0629, phi=0.0298, beta=0.00954, theta=0.451 |
| Adaptive-nearest random | 0.0457 ± 0.0012 | 9.2 ± 8.7 | 33.9 ± 3.5 | 7 | alpha0=0.226, phi=0.0972, beta=0.00703, theta=0.135 |
| SOM forgy | 0.0463 ± 0.0006 | 0.4 ± 0.3 | 41.1 ± 2.4 | - | alpha0=0.125 |
| SOM random | 0.0469 ± 0.0013 | 0.8 ± 1.5 | 41.4 ± 3.8 | 4 | alpha0=0.302 |
| DHS-SOM forgy | 0.0470 ± 0.0015 | 0.6 ± 1.0 | 43.1 ± 2.8 | 3 | alpha0=0.226, phi0=0.000627, gamma=1.49 |
| DHS-SOM random | 0.0471 ± 0.0014 | 0.3 ± 0.7 | 38.9 ± 2.2 | 4 | alpha0=0.413, phi0=1.77e-05, gamma=0.0512 |
| Conscience forgy | 0.0472 ± 0.0013 | 7.1 ± 5.7 | 37.5 ± 1.9 | 4 | alpha0=0.173, bias=0.102, beta=0.000599 |
| Conscience random | 0.0473 ± 0.0010 | 2.8 ± 3.7 | 36.7 ± 4.9 | 3 | alpha0=0.173, bias=0.102, beta=0.000599 |
| Adaptive-all forgy | 0.0482 ± 0.0010 | 0.5 ± 0.5 | 45.0 ± 2.4 | 0 | alpha0=0.522, phi=0.00777, beta=0.00129, theta=0.0208 |
| Adaptive-all random | 0.0486 ± 0.0010 | 0.2 ± 0.2 | 45.8 ± 2.8 | 0 | alpha0=0.522, phi=0.00777, beta=0.00129, theta=0.0208 |
<!-- TABLE_D:end -->

![scenario D](results/scenario_D_neighborhood_static.png)
![scenario D, QE vs TE](results/scenario_D_neighborhood_static_tradeoff.png)

- With `sigma0 = 3` the plain SOM orders the lattice (TE below 1%) and 41% of its
  nodes are the BMU of no sample. These are not stuck units: they are updated
  through their lattice neighbors and sit between the well-separated clusters.
  In this regime the dead ratio measures interpolating units, not a failure.
- **No mechanism improves the map.** DHS-SOM and conscience are within noise of
  the plain SOM in QE (conscience at a TE of 3–7%). `Adaptive-all` is selected
  with a negligible pull and is worse on 10/10 seeds.
- **`Adaptive-nearest` trades topology for quantization.** Its selected
  configurations lower QE by 1–3% (0.0449 / 0.0457 vs 0.0463, better than SOM
  (forgy) on 8 / 7 of 10 seeds) and raise TE from 0.4% to 20.5% (forgy) and 9.2%
  (random). Over the whole search (figure above,
  tuning seeds), 5 of its 32 trials have a lower QE than the best SOM trial, and 4
  of those 5 have a TE of about 10–21%.
- **Re-seeding is incompatible with the lattice.** The configuration that wins in
  the WTA regime (`phi = 0.997`) gives QE 0.071–0.073 and TE 92–94% here (best SOM
  trial: 0.0457 and 0%): a node that jumps onto a sample leaves its lattice
  neighborhood.

### E. Neighborhood SOM, distribution shift

<!-- TABLE_E:begin -->
| model | post-shift mean QE (15..29) | QE @14 (pre-shift) | QE @15 | final QE (@29) | TE % @14 | final TE % | dead % @14 | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|---|---|---|---|---|
| SOM random | 0.0372 ± 0.0052 | 0.0430 ± 0.0049 | 0.0430 ± 0.0057 | 0.0337 ± 0.0048 | 0.7 ± 0.4 | 4.6 ± 1.8 | 29.4 ± 2.2 | 29.2 ± 3.1 | 4 | alpha0=0.226 |
| Adaptive-nearest random | 0.0373 ± 0.0048 | 0.0419 ± 0.0048 | 0.0458 ± 0.0051 | 0.0334 ± 0.0047 | 0.9 ± 0.8 | 12.8 ± 4.5 | 26.4 ± 1.9 | 17.2 ± 6.4 | 5 | alpha0=0.0629, phi=0.0298, beta=0.00954, theta=0.451 |
| SOM forgy | 0.0373 ± 0.0051 | 0.0433 ± 0.0051 | 0.0423 ± 0.0056 | 0.0340 ± 0.0051 | 0.3 ± 0.5 | 3.5 ± 1.8 | 30.6 ± 2.5 | 28.6 ± 1.8 | - | alpha0=0.226 |
| Adaptive-nearest forgy | 0.0373 ± 0.0048 | 0.0430 ± 0.0049 | 0.0423 ± 0.0049 | 0.0345 ± 0.0051 | 1.5 ± 1.0 | 9.8 ± 4.9 | 27.8 ± 2.5 | 20.0 ± 3.0 | 4 | alpha0=0.226, phi=0.0972, beta=0.00703, theta=0.135 |
| DHS-SOM random | 0.0373 ± 0.0050 | 0.0436 ± 0.0043 | 0.0423 ± 0.0052 | 0.0336 ± 0.0048 | 1.1 ± 0.8 | 4.0 ± 2.5 | 28.9 ± 2.2 | 28.3 ± 3.0 | 5 | alpha0=0.226, phi0=0.000627, gamma=1.49 |
| Adaptive-all forgy | 0.0382 ± 0.0054 | 0.0451 ± 0.0053 | 0.0438 ± 0.0059 | 0.0346 ± 0.0061 | 1.4 ± 1.3 | 3.6 ± 1.5 | 28.1 ± 2.9 | 28.1 ± 3.2 | 1 | alpha0=0.522, phi=0.00777, beta=0.00129, theta=0.0208 |
| Adaptive-all random | 0.0384 ± 0.0050 | 0.0442 ± 0.0054 | 0.0429 ± 0.0053 | 0.0342 ± 0.0049 | 1.7 ± 1.4 | 3.8 ± 1.8 | 29.2 ± 3.8 | 28.6 ± 3.1 | 0 | alpha0=0.522, phi=0.00777, beta=0.00129, theta=0.0208 |
| DHS-SOM forgy | 0.0385 ± 0.0044 | 0.0426 ± 0.0052 | 0.0471 ± 0.0045 | 0.0345 ± 0.0046 | 0.2 ± 0.2 | 3.5 ± 1.0 | 31.1 ± 1.7 | 28.3 ± 4.3 | 1 | alpha0=0.0637, phi0=2.42e-05, gamma=0.079 |
| Conscience forgy | 0.0403 ± 0.0043 | 0.0446 ± 0.0056 | 0.0458 ± 0.0057 | 0.0373 ± 0.0045 | 5.7 ± 5.9 | 11.9 ± 9.8 | 27.8 ± 4.1 | 25.3 ± 3.6 | 0 | alpha0=0.173, bias=0.102, beta=0.000599 |
| Conscience random | 0.0407 ± 0.0043 | 0.0456 ± 0.0051 | 0.0456 ± 0.0045 | 0.0380 ± 0.0041 | 4.5 ± 5.6 | 10.5 ± 5.0 | 27.8 ± 3.3 | 25.6 ± 3.9 | 0 | alpha0=0.173, bias=0.102, beta=0.000599 |
<!-- TABLE_E:end -->

![scenario E](results/scenario_E_neighborhood_shift.png)
![scenario E, QE vs TE](results/scenario_E_neighborhood_shift_tradeoff.png)

- **The neighborhood is itself a recovery mechanism.** The plain SOM follows the
  shift without collapsing (post-shift QE 0.0372–0.0373, 29% dead, TE 3–5%), where
  the WTA SOM on the same data is stuck at 0.0530 with 89% dead (scenario C).
- **Nothing added to it helps.** All models are within 0.0372–0.0385 except
  conscience (0.0403–0.0407); no model beats SOM (forgy) on more than 5 of 10
  seeds. `Adaptive-nearest` lowers the final dead ratio from 29% to 17–20% and
  raises TE from 4% to 10–13%, at an unchanged QE.
- **Price of the lattice.** On the same data the WTA models with recovery reach
  0.0238–0.0241 (scenario C), 36% below the neighborhood SOM. Which one is
  preferable depends on whether the map is used as a codebook or for its topology;
  this experiment does not measure the value of the topology.

### F–L. Harder data: overlapping clusters, gradual shift, real images

Scenarios A–E use eight well-separated clusters and an abrupt shift. Scenarios F–L
repeat the WTA experiments on data where that is not the case. The tables show
the selection criterion of each scenario, in brackets its ratio to SOM (forgy) on
the same seeds and the final dead ratio; A, B and C are repeated for comparison.
The full tables, search logs and sweeps of F–L are in `results/tables.md`, the
per-scenario curves in `results/scenario_[F-L]_*.png`.

Stationary data:

<!-- OVERVIEW_STATIONARY:begin -->
| model | A. Static | B. Streaming | F. Overlapping clusters, static | I. Image colors, stream | K. Image patches, stream |
|---|---|---|---|---|---|
| SOM forgy | 0.0322 (1.00x, 0% dead) | 0.0350 (1.00x, 0% dead) | 0.2363 (1.00x, 0% dead) | 0.0384 (1.00x, 0% dead) | 0.1508 (1.00x, 0% dead) |
| SOM kmeans++ | 0.0318 (0.99x, 0% dead) | 0.0350 (1.00x, 0% dead) | 0.2360 (1.00x, 0% dead) | 0.0370 (0.96x, 0% dead) | 0.1473 (0.98x, 1% dead) |
| SOM random (sigma0=3) | 0.0469 (1.46x, 41% dead) | 0.0482 (1.38x, 36% dead) | 0.2804 (1.19x, 0% dead) | 0.0453 (1.18x, 2% dead) | 0.1633 (1.08x, 0% dead) |
| DHS-SOM forgy | 0.0331 (1.03x, 0% dead) | 0.0362 (1.04x, 1% dead) | 0.2352 (1.00x, 0% dead) | 0.0387 (1.01x, 0% dead) | 0.1504 (1.00x, 0% dead) |
| Adaptive-nearest forgy | 0.0309 (0.96x, 0% dead) | 0.0336 (0.96x, 0% dead) | 0.2361 (1.00x, 0% dead) | 0.0386 (1.00x, 0% dead) | 0.1494 (0.99x, 0% dead) |
| Adaptive-all forgy | 0.0308 (0.96x, 0% dead) | 0.0337 (0.96x, 0% dead) | 0.2361 (1.00x, 0% dead) | 0.0392 (1.02x, 0% dead) | 0.1494 (0.99x, 0% dead) |
| Conscience forgy | 0.0327 (1.02x, 0% dead) | 0.0355 (1.02x, 0% dead) | 0.2369 (1.00x, 0% dead) | 0.0395 (1.03x, 0% dead) | 0.1501 (1.00x, 0% dead) |
| FSCL forgy | 0.0317 (0.99x, 0% dead) | 0.0345 (0.99x, 0% dead) | 0.2360 (1.00x, 0% dead) | 0.0370 (0.96x, 0% dead) | 0.1492 (0.99x, 0% dead) |
| Neural gas forgy | 0.0320 (0.99x, 11% dead) | 0.0345 (0.99x, 11% dead) | 0.2355 (1.00x, 0% dead) | 0.0368 (0.96x, 0% dead) | 0.1460 (0.97x, 0% dead) |
| GNG-U | 0.0307 (0.95x, 0% dead) | 0.0331 (0.95x, 0% dead) | 0.2359 (1.00x, 0% dead) | 0.0375 (0.98x, 0% dead) | 0.1495 (0.99x, 1% dead) |
| Batch k-means kmeans++ | 0.0325 (1.01x, 0% dead) | 0.0353 (1.01x, 1% dead) | 0.2426 (1.03x, 0% dead) | 0.0375 (0.98x, 0% dead) | 0.1571 (1.04x, 7% dead) |
<!-- OVERVIEW_STATIONARY:end -->

Distribution shift:

<!-- OVERVIEW_SHIFT:begin -->
| model | C. Distribution shift | G. Overlapping clusters, shift | H. Gradual shift | J. Image colors, shift | L. Image patches, shift |
|---|---|---|---|---|---|
| SOM forgy | 0.0530 (1.00x, 89% dead) | 0.2400 (1.00x, 18% dead) | 0.0488 (1.00x, 89% dead) | 0.0446 (1.00x, 4% dead) | 0.1673 (1.00x, 1% dead) |
| SOM kmeans++ | 0.0530 (1.00x, 89% dead) | 0.2389 (1.00x, 15% dead) | 0.0487 (1.00x, 89% dead) | 0.0411 (0.92x, 5% dead) | 0.1643 (0.99x, 2% dead) |
| SOM random (sigma0=3) | 0.0372 (0.70x, 29% dead) | 0.2609 (1.09x, 0% dead) | 0.0486 (1.00x, 31% dead) | 0.0487 (1.10x, 1% dead) | 0.1782 (1.07x, 0% dead) |
| DHS-SOM forgy | 0.0530 (1.00x, 89% dead) | 0.2288 (0.95x, 2% dead) | 0.0504 (1.03x, 89% dead) | 0.0460 (1.02x, 4% dead) | 0.1711 (1.02x, 0% dead) |
| Adaptive-nearest forgy | 0.0238 (0.45x, 0% dead) | 0.2085 (0.87x, 0% dead) | 0.0299 (0.61x, 0% dead) | 0.0407 (0.92x, 0% dead) | 0.1695 (1.01x, 0% dead) |
| Adaptive-all forgy | 0.0244 (0.46x, 0% dead) | 0.2126 (0.89x, 0% dead) | 0.0301 (0.62x, 1% dead) | 0.0426 (0.95x, 3% dead) | 0.1693 (1.01x, 0% dead) |
| Conscience forgy | 0.0289 (0.54x, 1% dead) | 0.2301 (0.96x, 0% dead) | 0.0348 (0.71x, 2% dead) | 0.0422 (0.95x, 2% dead) | 0.1668 (1.00x, 0% dead) |
| FSCL forgy | 0.0556 (1.05x, 89% dead) | 0.2300 (0.96x, 6% dead) | 0.0510 (1.04x, 88% dead) | 0.0408 (0.92x, 1% dead) | 0.1655 (0.99x, 0% dead) |
| Neural gas forgy | 0.0285 (0.53x, 10% dead) | 0.2213 (0.92x, 0% dead) | 0.0372 (0.76x, 48% dead) | 0.0378 (0.86x, 0% dead) | 0.1567 (0.94x, 0% dead) |
| GNG-U | 0.0241 (0.45x, 0% dead) | 0.2094 (0.87x, 0% dead) | 0.0307 (0.63x, 0% dead) | 0.0379 (0.86x, 0% dead) | 0.1589 (0.96x, 0% dead) |
| Batch k-means kmeans++ | 0.0490 (0.93x, 81% dead) | 0.2454 (1.02x, 24% dead) | 0.0488 (1.00x, 88% dead) | 0.0417 (0.94x, 4% dead) | 0.1708 (1.03x, 8% dead) |
| Batch k-means kmeans++ (oracle re-init) | 0.0241 (0.45x, 0% dead) | 0.2117 (0.88x, 0% dead) | - | 0.0372 (0.84x, 0% dead) | 0.1663 (1.00x, 10% dead) |
<!-- OVERVIEW_SHIFT:end -->

![overview](results/overview.png)

- **Stationary data (F, I, K): nothing to recover.** A data-initialized SOM has no
  dead units, and no mechanism improves on it: every model except batch k-means
  and the neighborhood SOM is within 4% of SOM (forgy), and the ones that are up
  to 4% better (FSCL, neural gas) are not better than SOM (kmeans++) by more than
  1%. In F and K the search selects a configuration of the adaptive variant whose
  result does not depend on `phi` or on the pull mode, i.e. the gate never fires.
  Forcing the gate to be eager costs accuracy, as in A: in K, `beta = 1/N` gives 0.1632 and `theta = 0.5`
  gives 0.1619, where the plain SOM has 0.1508.
- **A gradual shift between separate clusters is as bad as an abrupt one (H).**
  The units die one by one as the old clusters fade, and the plain SOM ends at
  88.9% dead as in C. FSCL (88% dead) and DHS-SOM do not recover, conscience and
  neural gas recover partially (0.71× and 0.76× the error of the plain SOM, neural
  gas with 48% dead), and the adaptive variant (0.61×) and GNG-U (0.63×) recover
  completely; the adaptive variant is better than GNG-U on 10/10 seeds, by 2.6%.
  A slower change does not help the mechanisms that only bias the competition.
- **Overlap removes most of the problem (G).** With overlapping clusters an abrupt
  shift leaves 29% of the units of the plain SOM dead in the first epoch and 18%
  at the end, instead of 89%. The adaptive variant and GNG-U still give the lowest
  error (0.2085 / 0.2094, 13% below the plain SOM, both ahead of the oracle
  re-initialization at 0.2117), but the gap is a quarter of the one in C.
- **This is the one condition in which the original DHS-SOM rule helps.** In G it
  is 5% better than SOM (forgy), on 10/10 seeds, with its default hyperparameters:
  when the clusters overlap, the data mean that the pull drags idle units to lies
  inside the data. It is level with conscience and FSCL, the adaptive variant is
  another 9% lower, and only 4 of its 16 search trials beat the best trial of SOM
  (forgy).
- **Real images: a shift kills almost no units, and dead-unit recovery buys little
  (J, L).** After switching halves of the photograph the plain SOM has 4% (colors)
  and 1% (patches) dead units. On colors the adaptive variant is 8% better than
  SOM (forgy), but so is SOM (kmeans++) without any mechanism (the two differ by
  1%); on patches it is not better than SOM (forgy) (1.01×, better on 3/10 seeds).
- **On the image data neural gas is the best model.** It has the lowest error of
  all tunable models in I, J, K and L (in I and J within 1% of the runner-up) and
  is 14% (J) and 6% (L) better than SOM (forgy) after the shift, close to the
  oracle in J and ahead of it in L, where re-seeding k-means on one block leaves
  10% of the clusters empty. GNG-U follows (14% and 4%). The plain SOM is not held
  back by dead units there (at most 5%), so the gain of these two comes from how
  they move the live units, which a dead-unit mechanism does not change. Part N
  below takes neural gas apart to see where its gain comes from.

Sensitivity to the pull coefficient in F–L:

![sensitivity to phi, generalization](results/sensitivity_phi_generalization.png)

- Where recovery matters (G, H) the picture of C repeats: the error is lowest at
  `phi = 1`, `pull="nearest"` works over the whole range (in G even `phi = 0.05`
  is 10% below the plain SOM), and `pull="all"` approaches it only for a large
  `phi` (G: within 2% from `phi = 0.8`; H: only at `phi = 1`).
- Where few units die (I, J, K, L) the pull coefficient has little effect:
  `pull="nearest"` is flat in all four; `pull="all"` improves by 8% from
  `phi = 0.05` to `phi = 0.9` in J. In F and K the selected gate never fires, so
  the two pull modes coincide.

### N. Why does neural gas do well where few units die?

Neural gas differs from winner-takes-all learning in two ways at once. The
competition is *soft*: every unit moves toward every sample, with a step that
decays with its distance rank, `exp(-rank / lambda)`. And the softness is
*annealed*: the range `lambda` starts wide (`lam0`) and shrinks to `lam_end`.
Part N runs variants that keep one ingredient each:

| variant | what it tests |
|---|---|
| `Neural gas forgy (hard end)` | annealing only: `lam_end = 0.001`, so the range is below 0.16 from epoch 14 on (the second-nearest unit takes under 0.2% of the winner's step) and the rule is WTA for the second half of training |
| `Rank-soft constant forgy` | softness only: the same range `lam_c` in every epoch, no annealing |
| `SOM forgy (sigma0=1)` | softness over the lattice instead of the distance rank: the four lattice neighbors of the winner take 61% of its step, in every epoch |
| `Neural gas kmeans++` | another initialization |
| `Neural gas + re-seeding forgy` | neural gas plus the win-frequency gate of the adaptive variant (`pull="nearest"`) |

They use the protocol of the scenarios (16 search trials, tuning seeds 100–102,
evaluation seeds 0–9) on C, G, H and I–L. Five models of the main experiments
are re-run with the configuration selected there, to record the effective number
of units for them; the code checks that these re-runs reproduce the main curves
exactly. Cells: selection criterion (ratio to SOM (forgy) on the same seeds,
final effective number of units out of 36).

<!-- ABLATION_OVERVIEW:begin -->
| model | C. Distribution shift | G. Overlapping clusters, shift | H. Gradual shift | I. Image colors, stream | J. Image colors, shift | K. Image patches, stream | L. Image patches, shift |
|---|---|---|---|---|---|---|---|
| SOM forgy | 0.0530 (1.00x, 4.0 eff.) | 0.2400 (1.00x, 26.6 eff.) | 0.0488 (1.00x, 4.0 eff.) | 0.0384 (1.00x, 24.4 eff.) | 0.0446 (1.00x, 19.1 eff.) | 0.1508 (1.00x, 20.6 eff.) | 0.1673 (1.00x, 15.1 eff.) |
| SOM kmeans++ | 0.0530 (1.00x, 4.0 eff.) | 0.2389 (1.00x, 27.8 eff.) | 0.0487 (1.00x, 4.0 eff.) | 0.0370 (0.96x, 25.6 eff.) | 0.0411 (0.92x, 20.8 eff.) | 0.1473 (0.98x, 20.0 eff.) | 0.1643 (0.99x, 14.7 eff.) |
| Adaptive-nearest forgy | 0.0238 (0.45x, 32.8 eff.) | 0.2085 (0.87x, 34.6 eff.) | 0.0299 (0.61x, 32.4 eff.) | 0.0386 (1.00x, 26.4 eff.) | 0.0407 (0.92x, 27.8 eff.) | 0.1494 (0.99x, 23.6 eff.) | 0.1695 (1.01x, 15.2 eff.) |
| GNG-U | 0.0241 (0.45x, 30.0 eff.) | 0.2094 (0.87x, 34.5 eff.) | 0.0307 (0.63x, 30.0 eff.) | 0.0375 (0.98x, 22.5 eff.) | 0.0379 (0.86x, 24.3 eff.) | 0.1495 (0.99x, 16.9 eff.) | 0.1589 (0.96x, 17.1 eff.) |
| Neural gas forgy | 0.0285 (0.53x, 27.7 eff.) | 0.2213 (0.92x, 34.6 eff.) | 0.0372 (0.76x, 16.8 eff.) | 0.0368 (0.96x, 24.4 eff.) | 0.0378 (0.86x, 24.0 eff.) | 0.1460 (0.97x, 22.9 eff.) | 0.1567 (0.94x, 20.0 eff.) |
| Neural gas forgy (hard end) | 0.0530 (1.00x, 4.0 eff.) | 0.2385 (0.99x, 26.9 eff.) | 0.0451 (0.92x, 7.0 eff.) | 0.0365 (0.95x, 27.0 eff.) | 0.0404 (0.92x, 20.1 eff.) | 0.1456 (0.97x, 22.6 eff.) | 0.1587 (0.95x, 17.6 eff.) |
| Rank-soft constant forgy | 0.0319 (0.60x, 26.3 eff.) | 0.2249 (0.94x, 33.4 eff.) | 0.0369 (0.75x, 20.7 eff.) | 0.0374 (0.97x, 25.5 eff.) | 0.0386 (0.87x, 26.1 eff.) | 0.1471 (0.98x, 21.5 eff.) | 0.1581 (0.95x, 20.2 eff.) |
| SOM forgy (sigma0=1) | 0.0347 (0.65x, 21.4 eff.) | 0.2473 (1.03x, 33.4 eff.) | 0.0411 (0.84x, 22.1 eff.) | 0.0470 (1.22x, 24.9 eff.) | 0.0461 (1.04x, 24.8 eff.) | 0.1635 (1.08x, 23.6 eff.) | 0.1751 (1.05x, 24.5 eff.) |
| Neural gas kmeans++ | 0.0285 (0.53x, 27.7 eff.) | 0.2214 (0.92x, 33.1 eff.) | 0.0372 (0.76x, 16.7 eff.) | 0.0369 (0.96x, 28.0 eff.) | 0.0376 (0.85x, 23.8 eff.) | 0.1456 (0.97x, 22.3 eff.) | 0.1575 (0.95x, 20.8 eff.) |
| Neural gas + re-seeding forgy | 0.0244 (0.46x, 32.7 eff.) | 0.2107 (0.88x, 33.9 eff.) | 0.0311 (0.64x, 30.0 eff.) | 0.0365 (0.95x, 24.9 eff.) | 0.0386 (0.87x, 24.2 eff.) | 0.1463 (0.97x, 23.5 eff.) | 0.1582 (0.95x, 16.7 eff.) |
<!-- ABLATION_OVERVIEW:end -->

![ablation overview](results/ablation_overview.png)

- **Stationary image data (I, K): the gain is the annealing, and it is the size
  of a better initialization.** With a hard end neural gas is as good as with
  its tuned final range (0.99 and 1.00 times the criterion of neural gas), so
  late softness adds nothing here. Both are 3–5% better than SOM (forgy), but SOM (kmeans++) is too: neural
  gas is 0.5% and 0.9% below it (better on 4 and 7 of 10 seeds), the hard-end
  variant 1.3% and 1.2% (7 and 9 of 10). A wide initial range makes neural gas
  forget where it started — with Forgy and with k-means++ initialization its
  criterion differs by at most 0.5% in all seven scenarios — and that is worth
  about as much as seeding a plain SOM well.
- **After a shift what matters is that the competition is still soft.** Under
  every shift the search selects a neural gas whose range is still 1.0–2.4 at the
  shift epoch (`lam_end` 0.30–0.46). With a hard end the recovery is gone where
  units die: 1.00× in C (4 effective units, 88.9% dead, like the plain SOM),
  0.99× in G, 0.92× instead of 0.76× in H. On the image colors (J) the hard-end
  variant keeps 8 of the 14 percentage points (0.92× instead of 0.86×, worse than
  neural gas on 10/10 seeds), which is the level of SOM (kmeans++); on the image
  patches (L) it loses nothing (0.95× vs 0.94×).
- **Annealing is not needed for that.** A constant range without any annealing
  is within 2% of neural gas in six of the seven scenarios (G, H, I, J, K, L:
  ratio 0.99–1.02); only in C is it 12% behind (0.60× vs 0.53×).
- **Soft over the distance rank, not over the lattice.** Updating the four
  lattice neighbors instead helps only where most units die (C 0.65×, H 0.84×)
  and is 3–22% worse than the plain SOM in the other five scenarios. The lattice
  variant has no tunable strength, so this compares one fixed neighborhood with
  a tuned rank range.

How soft the competition has to stay (ratio to SOM (forgy); red: neural gas as a
function of its final range, violet: the constant range):

![ablation range](results/ablation_range.png)

- A range up to 0.1 is WTA: the constant-range model then equals a plain SOM
  with the same learning rate. The useful band is narrow and the same
  everywhere: the constant range is best at 1 in five of seven scenarios (at 0.5
  in I, level between 1 and 2 in C), and neural gas is best with a final range
  of 0.3 in five of seven (flat in K and L, where every final range up to 0.3
  gives 0.94–0.97×). That is a second-nearest unit taking between 4% and 37% of
  the winner's step.
- Softer than that costs accuracy: a constant range of 5 is between 14% worse
  than the plain SOM and twice its error in every scenario, and a final range of 1 is worse than 0.3 in
  all seven.

Quantization error and codebook usage around the abrupt shifts:

![ablation curves](results/ablation_curves.png)

- **A shift unbalances the codebook much more than the dead ratio says.** In the
  first block after the shift the effective number of units of SOM (forgy) falls
  from 21.8 to 15.7 on the image colors (4.7% dead) and from 21.9 to 13.0 on the
  image patches (1.4% dead); neural gas stays at 24.0 and 23.1. Units that still
  win an occasional sample are not dead, so no dead-unit gate fires, but the
  codebook is spent on the wrong region.
- **Balanced usage is not the goal, though.** The adaptive variant ends at 27.8
  effective units in J and is 8% better than the plain SOM, neural gas at 24.0
  and is 14% better; the lattice variant has the most balanced codebook in L
  (24.5) and the highest error. Even on stationary image data a well-trained
  codebook uses 17–28 effective units, not 36. The metric shows that a shift
  misallocates the codebook; it does not rank the models.
- **Soft competition and re-seeding fix different problems, and they combine.**
  Neural gas recovers from a shift onto uncovered data only partially (C: 10%
  dead, H: 48% dead), and pays for it before the shift: its selected
  configuration in C has an error of 0.0389 at epoch 14, where the plain SOM has
  0.0245. Adding the gate of the adaptive variant brings it to 0.46× in C, 0.88×
  in G and 0.64× in H (15%, 5% and 16% below neural gas, 10/10 seeds each; 1–4%
  above the adaptive variant) and leaves it level with neural gas on the image
  data (0.99–1.02×), where it is 2–6% below the adaptive variant. Over the seven
  scenarios its largest distance to the best tunable model is 4.0%; GNG-U, which
  also combines a neighborhood update with relocation, has 2.9%, the adaptive
  variant 8.2% and neural gas 24.6%. On the image data the search turns the
  re-seeding almost off (`phi` < 0.01 in J and K), and the combination has six
  hyperparameters for the same 16 trials.

## Answers

**When is a dead-unit recovery mechanism needed?**

- *Not* on stationary data, static or streaming, if a small sample is available
  for initialization: Forgy or k-means++ leaves no dead units, and the best
  mechanisms add 3–5% with tuning and can subtract more without it (A, B).
- When, during training, the data moves to a region that the codebook does not
  cover and only the winner is updated — abruptly (C) or gradually (H): no
  initialization can help, the error of every model without recovery is 1.6–2.2
  times that of a working mechanism, and such a mechanism reaches the level of an
  oracle re-initialization.
- Hardly when the new data overlaps the old (G, J, L): few units die (18%, 4%,
  1%), and recovery is worth 13% with overlapping clusters and between 8% and
  nothing on the image data.
- Not when a real lattice neighborhood is used (D, E): the neighborhood already
  prevents stranded units, and the tested mechanisms trade topographic error for
  quantization error instead of improving both.

**Which design elements make a mechanism work (WTA regime)?**

- *The target decides.* Idle units have to be placed on data that is currently
  badly represented: next to the highest-error unit (GNG-U) or onto a current
  sample (adaptive variant with `phi = 1`). Making idle units more competitive
  where they are (conscience, FSCL) fails when they are far from the data, and
  pulling them toward every sample (DHS-SOM, `pull="all"` with `phi < 1`) collects
  them at the data mean.
- *The signal has to be per unit.* DHS-SOM pulls every non-winner on a global
  schedule and therefore also moves units that are alive. A win-frequency floor
  and GNG-U's utility both identify idle units well enough; under shift the exact
  gate settings hardly matter, on stationary data an eager gate costs accuracy.
- *Gradualness is not an ingredient.* The best pull coefficient is `phi = 1` in
  every sweep in which the pull has an effect (A, B, C, G, H).
- *Dead units are not the whole story on real data.* On the image data the
  models that update more than the winner (neural gas, GNG-U) are the best ones
  although almost no unit is dead. Part N separates two reasons: annealing from a
  wide range replaces a good initialization (worth about as much as k-means++
  seeding), and a small residual softness, with the second-nearest unit taking
  a few percent to a third of the winner's step, lets the codebook follow a
  shift that leaves units alive but badly placed. A dead-unit gate cannot see
  that case, and soft competition alone does not fully recover from a shift
  onto uncovered data; the two are complementary.

**Where does that leave DHS-SOM?**

- The original rule has neither element: no per-unit signal and a target at the
  data mean. Its measurable benefits are two: relative to a standard SOM started
  from the same bad initialization on stationary data, where a better
  initialization is the simpler fix, and under a shift between overlapping
  clusters (G), where it gains 5% and the adaptive variant and GNG-U gain 13%.
  In all other conditions it is equal to or worse than the plain SOM.
- `AdaptiveDHSSOM` works, but in its working configuration it is online re-seeding
  of dead units, which is an existing technique, and it does not beat GNG-U in
  final error. What it offers in these experiments is practical: a fixed codebook
  size, one extra state variable per unit, defaults that work under shift, and
  faster recovery than GNG-U (which is slightly better on stationary data). Its
  benefit is confined to shifts onto uncovered data; on the image data it is no
  better than a k-means++ initialization.

## Known limitations

- The data is still narrow: synthetic clusters in 3-D, and one photograph (as
  RGB pixels and as 16-D patches). One grid size (36 units), at most 16
  dimensions, and shifts that replace the whole distribution; a drift of cluster
  positions, a recurring shift, larger codebooks and other real data are not
  tested. The image results in particular rest on a single image.
- F–L use a reduced set of models (data-driven initialization only) and only the
  WTA regime.
- The literature baselines are re-implementations from the published descriptions
  with the simplifications listed above (in particular GNG-U capped at 36 units,
  FSCL without count decay, neural gas annealed over the whole run). A tuned
  reference implementation may behave differently; the search budget of 16 trials
  is small for GNG-U, which has five hyperparameters.
- The sensitivity sweeps vary one hyperparameter at a time around one selected
  configuration; interactions (for example `phi` with `beta`) are not explored.
- Part N explains the behavior of neural gas by removing ingredients, not by
  measuring the mechanism directly: that soft updates let the neighbors of a
  winner follow it into a newly populated region is an interpretation of the
  ablation. Its lattice variant has a fixed neighborhood strength, its
  combination model has six hyperparameters for 16 search trials, and the
  effective number of units describes usage without being a quality measure.
- In the neighborhood regime only one neighborhood schedule (`sigma0 = 3`,
  decaying to 1) is tested, hyperparameters are selected by QE only, and
  topographic error is the only topology measure. A selection criterion that
  weighs TE would pick other configurations.
- Equal-budget random search treats models with one hyperparameter and models
  with five alike; the search summaries in `results/tables.md` show how much each
  result depends on that.

## References

- D. DeSieno, "Adding a conscience to competitive learning", ICNN 1988.
- S. C. Ahalt, A. K. Krishnamurthy, P. Chen, D. E. Melton, "Competitive learning
  algorithms for vector quantization", Neural Networks 3(3), 1990.
- T. M. Martinetz, S. G. Berkovich, K. J. Schulten, "'Neural-gas' network for
  vector quantization and its application to time-series prediction", IEEE
  Transactions on Neural Networks 4(4), 1993.
- B. Fritzke, "A growing neural gas network learns topologies", NIPS 1995.
- B. Fritzke, "A self-organizing network that can follow non-stationary
  distributions", ICANN 1997.
- K. Kiviluoto, "Topology preservation in self-organizing maps", ICNN 1996.
- E. W. Forgy, "Cluster analysis of multivariate data: efficiency versus
  interpretability of classifications", Biometrics 21, 1965.
- J. MacQueen, "Some methods for classification and analysis of multivariate
  observations", Berkeley Symposium on Mathematical Statistics and Probability,
  1967.
- D. Arthur, S. Vassilvitskii, "k-means++: the advantages of careful seeding",
  SODA 2007.
- P. Dhariwal, H. Jun, C. Payne, J. W. Kim, A. Radford, I. Sutskever, "Jukebox: a
  generative model for music", arXiv:2005.00341, 2020.
- N. Zeghidour, A. Luebs, A. Omran, J. Skoglund, M. Tagliasacchi, "SoundStream: an
  end-to-end neural audio codec", IEEE/ACM TASLP 30, 2021.
