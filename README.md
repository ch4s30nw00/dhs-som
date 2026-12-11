# DHS-SOM: Resolving the Dead Neurons Problem in Kohonen Networks via Dynamic Hebbian Scheduling

NumPy implementation of **DHS-SOM** (Dynamic Hebbian Scheduling Self-Organizing Map),
a Kohonen SOM extension that rescues *dead neurons* — nodes that never win the
winner-takes-all (WTA) competition and therefore never receive weight updates
(`dw = 0`) — together with the baselines and experiments needed to judge when such
a rescue mechanism is actually worth having.

Dead units are not just wasted capacity: they shrink the effective codebook, so the
same input space must be quantized by fewer prototypes, which raises the average
quantization error and degrades the precision of the final topological mapping
(DeSieno 1988; Ahalt et al. 1990).

## What the experiments show (short version)

All numbers below are produced by `python experiments.py`.

1. **On a fixed dataset, DHS-SOM loses clearly to a plain SOM with a data-driven
   initialization.** DHS-SOM lowers the dead ratio relative to a standard SOM that
   starts from the *same bad initialization* (49.7% vs 72.8% dead, QE 0.0503 vs
   0.0549 over 10 seeds), but a standard SOM initialized with Forgy or k-means++
   has 0% dead nodes and QE 0.0322 / 0.0318. Initialization fixes the problem that
   DHS-SOM only reduces.
2. **Dead neurons here are not caused by "far" initialization.** Uniform random
   initialization over the data range leaves 73.1% of the nodes dead as well. The
   cause is nodes placed where there is no data; in the strict-WTA regime this is
   the empty-cluster problem of online k-means (see below).
3. **A stationary stream does not change the picture.** If the first 64 samples
   may be used for initialization, Forgy / k-means++ on that chunk is enough.
4. **Under an abrupt distribution shift, initialization no longer helps, and
   neither does DHS-SOM.** After the shift every model without a recovery
   mechanism is left with about 4 live nodes out of 36 (81–89% dead), including
   DHS-SOM, with or without decay of its pull. The win-frequency-gated variant added here
   (`AdaptiveDHSSOM`) returns to 0% dead and matches a k-means that is re-seeded at
   the shift by an oracle — but the configuration the search selects (`phi ≈ 1`)
   is effectively online re-seeding of dead units, not a gentle Hebbian pull.

## Method

### DHS-SOM

The standard SOM update is decoupled into two branches via condition-based gating:

```
dw_j(p) = alpha(p) * h_j(p) * (x - w_j)   if j in Lambda(p)     (competitive)
dw_j(p) = phi(p)          * (x - w_j)     if j not in Lambda(p) (Hebbian pull)
```

The auxiliary pulling coefficient follows an epoch-dependent decay schedule,
with the constraint `phi(p) << alpha(p)`:

```
phi(p) = phi0 / (1 + gamma * p)
```

Early epochs: `phi(p)` moves non-winning nodes toward the data.
Late epochs: `phi(p) -> 0`, so training reverts to pure competitive fine-tuning.

Two properties of this rule matter for the results:

- every node outside `Lambda` is pulled on every sample, *including nodes that are
  alive and well placed*;
- each of them is pulled toward every sample, i.e. toward the running **mean** of
  the data, which for multi-modal data is usually a place with no data.

### Relation to online k-means

The experiments use `sigma0 = 0.8`, so the neighborhood contains only the winner
and the standard SOM update is

```
w_bmu += alpha(p) * (x - w_bmu)
```

This is online (MacQueen-style) k-means with `k = n_nodes` and a decaying step
size; the lattice plays no role. A dead neuron is an empty cluster, and the
classic remedies for empty clusters apply: place the initial centroids on data
(Forgy, k-means++), or re-seed empty clusters during training. `kmeans.py`
therefore adds batch k-means (Lloyd) with the same `k` as a reference; empty
clusters are left in place and counted as dead.

### AdaptiveDHSSOM (win-frequency-gated pull)

`AdaptiveDHSSOM` replaces the epoch schedule of DHS-SOM by a per-node,
state-dependent gate:

```
f_j <- (1 - beta) * f_j + beta * [j == BMU]      win-frequency EMA, f_j(0) = 1/N
j is starved  iff  f_j < theta / N
dw_j = phi * (x - w_j)   for starved nodes outside Lambda (see pull modes)
```

The competitive branch is exactly the standard SOM, so nodes that carry
quantization load are never moved by the pull, and the pull never switches off.

- `pull="nearest"` (default): per sample only the starved node closest to `x` is
  pulled, so starved nodes spread over different regions instead of collapsing
  onto the data mean.
- `pull="all"`: every starved node is pulled (the literal "DHS pull, gated by win
  frequency"); kept as an ablation.

Hyperparameters and their defaults: `phi = 0.5` (constant; it only moves nodes
without load, so `phi << alpha` is not required), `beta = 1 / (5 N)` (a window in
which a node with the fair share `1/N` wins about 5 times), `theta = 0.1` (a node
is flagged after about `11.5 N` samples without a win).

Relation to DeSieno (1988) conscience learning: both keep an EMA of each node's
win frequency. Conscience uses it as a *bias on the competition*, which handicaps
frequent winners and drives the codebook toward equiprobable use. Here it is only
a *binary gate on the auxiliary branch*: the nearest node always wins, only a floor
on usage (`theta / N`) is enforced, and no bias constant in distance units is
needed. With `pull="nearest"` and `phi = 1` the starved node jumps onto the current
sample, i.e. the method becomes online re-seeding of dead codebook entries.

## Files

| file | description |
|---|---|
| `som.py` | Standard Kohonen SOM (NumPy); `init` = `random`, `far`, `forgy`, `kmeans++`; RGB color data |
| `dhs_som.py` | `DHSSOM` (original rule) and `AdaptiveDHSSOM` (win-frequency-gated pull) |
| `kmeans.py` | `BatchKMeans` — Lloyd's algorithm with `k = n_nodes`, same interface |
| `scenarios.py` | Scenarios A/B/C, random search, multi-seed evaluation, tables, figures |
| `experiments.py` | Entry point: original single-seed comparison + all scenarios |
| `results/` | Output of `experiments.py`: `tables.md`, `results.json`, `scenario_*.png` |

## Run

```bash
python experiments.py                 # everything: original comparison + scenarios A, B, C
python experiments.py --only legacy   # original single-seed comparison -> comparison.png
python experiments.py --only C        # a single scenario (A, B or C)
python experiments.py --replot        # rebuild tables/figures from results/results.json
python som.py                         # baseline demo (10x10 grid, RGB color data)
```

Requires Python 3.10+, `numpy`, `matplotlib` (no other dependencies). The full run
trains about 2,100 models and takes roughly 20-30 minutes on a 4-core laptop; it is
deterministic and independent of `--jobs`. `--trials` and `--seeds` shrink the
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
cluster on their way to the mean; it depends on that geometry.

## Scenario experiments

### Protocol

All scenarios keep the regime of the original experiment (6x6 grid, `sigma0=0.8`,
30 epochs of 640 samples, noise 0.05, `far_ratio=0.3`).

| scenario | data | initialization may use | metrics computed on |
|---|---|---|---|
| **A. Static** | one fixed dataset of 8 clusters | the whole dataset | the dataset |
| **B. Streaming** | single pass, 30 blocks of 640 fresh i.i.d. samples | the first 64 samples | a held-out test set of 2,000 samples |
| **C. Shift** | epochs 0–14: 4 of the 8 clusters; epochs 15–29: the other 4. The 4/4 split is drawn at random per seed | the first-phase data | the data of the current phase |

- **Models**: standard SOM × {random, far, forgy, kmeans++}; DHS-SOM and
  `AdaptiveDHSSOM` (both pull modes) × {far, forgy}; batch k-means (k-means++
  seeding, one Lloyd iteration per epoch on that epoch's data). References: a SOM
  with a real lattice neighborhood (`sigma0=3`, the classic remedy); for C only,
  DHS-SOM with `gamma=0` (a pull that never decays) and batch k-means re-seeded on
  the new data at the shift (an oracle that knows when the shift happens).
- **Search**: every model gets the same budget, 16 random-search trials per
  scenario (trial 0 = its defaults, 15 log-uniform draws), scored on tuning seeds
  100–102. Models that share a hyperparameter are tried on the same values of it.
  Batch k-means has nothing to tune. `sigma0` is part of the regime and not tuned.
- **Selection criterion**: final QE (A), final test QE (B), mean QE over the
  post-shift epochs 15–29 (C).
- **Evaluation**: the selected configuration is run on seeds 0–9, disjoint from
  the tuning seeds; tables report mean ± std over these 10 seeds. A seed fixes the
  data and the model RNG, so comparisons across models are paired. "dead" is the
  fraction of nodes that are the BMU of no evaluation sample.

Search ranges (log-uniform):

| hyperparameter | range | used by |
|---|---|---|
| `alpha0` | [0.05, 1] | all online models |
| `phi0` | [1e-05, 0.1] | DHS-SOM |
| `gamma` | [0.05, 5] | DHS-SOM |
| `phi` | [0.001, 1] | Adaptive |
| `beta` | [0.000556, 0.0278] (= [0.02, 1] / N) | Adaptive |
| `theta` | [0.01, 0.5] | Adaptive |

The complete search log (score of every trial) is in `results/results.json`, and
`results/tables.md` lists it by pull strength for the DHS-type models.

### A. Static

<!-- TABLE_A:begin -->
| model | final QE | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|
| Adaptive-all far | 0.0308 ± 0.0007 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all forgy | 0.0308 ± 0.0006 | 0.0 ± 0.0 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest forgy | 0.0309 ± 0.0006 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest far | 0.0309 ± 0.0007 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| SOM kmeans++ | 0.0318 ± 0.0008 | 0.0 ± 0.0 | 8 | alpha0=0.226 |
| SOM forgy | 0.0322 ± 0.0010 | 0.0 ± 0.0 | - | alpha0=0.181 |
| Batch k-means kmeans++ | 0.0325 ± 0.0007 | 0.0 ± 0.0 | 5 | - |
| DHS-SOM forgy | 0.0331 ± 0.0011 | 0.0 ± 0.0 | 0 | alpha0=0.413, phi0=1.77e-05, gamma=0.0512 |
| SOM random (sigma0=3) | 0.0469 ± 0.0013 | 41.4 ± 3.8 | 0 | alpha0=0.302 |
| DHS-SOM far | 0.0503 ± 0.0007 | 49.7 ± 0.8 | 0 | alpha0=0.522, phi0=0.00134, gamma=2.55 |
| SOM random | 0.0520 ± 0.0015 | 73.1 ± 3.9 | 0 | alpha0=0.125 |
| SOM far | 0.0549 ± 0.0020 | 72.8 ± 4.1 | 0 | alpha0=0.657 |
<!-- TABLE_A:end -->

![scenario A](results/scenario_A_static.png)

- **Forgy and k-means++ beat DHS-SOM by a wide margin**: 0.0322 / 0.0318 with no
  dead nodes versus 0.0503 with 49.7% dead for DHS-SOM (far). DHS-SOM (far) is
  worse than SOM (forgy) on all 10 seeds.
- DHS-SOM does improve on the standard SOM *with the same far initialization*
  (0.0503 vs 0.0549, better on 10/10 seeds).
- **With a good initialization the DHS pull is harmful.** For DHS-SOM (forgy) the
  search picks the weakest pull it was offered (`phi0 = 1.8e-5`), and the result
  is still worse than SOM (forgy) on 10/10 seeds. Every trial with
  `phi0 >= 5e-4` ends at QE 0.049 or worse on the tuning seeds (search log in
  `results/tables.md`): pulling all non-winners toward every sample drags live
  nodes out of their clusters.
- The adaptive variant is the best model (0.0308–0.0309, 0% dead), about 3% below
  SOM (kmeans++) and 4% below SOM (forgy), from either initialization. Two caveats:
  the margin is small, and it is reached only by the one trial with `phi = 0.997`,
  where a starved node jumps onto the current sample (re-seeding) and the two pull
  modes coincide. With `phi <= 0.65` and far initialization, `nearest` reaches
  0.037–0.043 and `all` 0.048–0.056 on the tuning seeds — better than DHS-SOM for
  `nearest`, worse than Forgy for both.
- The SOM with a real neighborhood (`sigma0=3`) has fewer dead nodes than the WTA
  SOM from the same random initialization (41.4% vs 73.1%) but is far from the
  data-initialized models in QE.

### B. Streaming

<!-- TABLE_B:begin -->
| model | final test QE | mean test QE over stream | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|
| Adaptive-nearest far | 0.0335 ± 0.0006 | 0.0342 ± 0.0003 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest forgy | 0.0336 ± 0.0005 | 0.0341 ± 0.0004 | 0.3 ± 0.8 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all far | 0.0336 ± 0.0004 | 0.0351 ± 0.0006 | 0.0 ± 0.0 | 9 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all forgy | 0.0337 ± 0.0007 | 0.0341 ± 0.0004 | 0.0 ± 0.0 | 8 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| SOM forgy | 0.0350 ± 0.0009 | 0.0354 ± 0.0009 | 0.0 ± 0.0 | - | alpha0=0.0513 |
| SOM kmeans++ | 0.0350 ± 0.0008 | 0.0355 ± 0.0008 | 0.0 ± 0.0 | 5 | alpha0=0.125 |
| Batch k-means kmeans++ | 0.0353 ± 0.0007 | 0.0355 ± 0.0007 | 0.6 ± 1.1 | 5 | - |
| DHS-SOM forgy | 0.0362 ± 0.0013 | 0.0372 ± 0.0011 | 1.1 ± 1.8 | 0 | alpha0=0.0513, phi0=5.18e-05, gamma=1.5 |
| SOM random (sigma0=3) | 0.0482 ± 0.0008 | 0.1315 ± 0.0038 | 36.4 ± 4.6 | 0 | alpha0=0.522 |
| DHS-SOM far | 0.0509 ± 0.0010 | 0.0559 ± 0.0010 | 49.4 ± 1.7 | 0 | alpha0=0.5, phi0=0.0005, gamma=0.5 |
| SOM random | 0.0517 ± 0.0013 | 0.0532 ± 0.0010 | 68.6 ± 5.3 | 0 | alpha0=0.173 |
| SOM far | 0.0524 ± 0.0017 | 0.0548 ± 0.0014 | 68.9 ± 4.6 | 0 | alpha0=0.413 |
<!-- TABLE_B:end -->

![scenario B](results/scenario_B_streaming.png)

- A 64-sample warm-up chunk is enough for Forgy / k-means++: SOM (forgy) and SOM
  (kmeans++) reach 0.0350 with no dead nodes, again far ahead of DHS-SOM (far)
  at 0.0509 with 49.4% dead (worse on 10/10 seeds).
- DHS-SOM (forgy) is again slightly worse than SOM (forgy) (0.0362 vs 0.0350,
  worse on 10/10 seeds).
- The adaptive variant is about 4% better than SOM (forgy) (0.0335–0.0337), again
  only with `phi ≈ 1`, and it makes the initialization irrelevant: started from
  the far initialization it reaches the same error as from Forgy.

Not being able to see the data in advance is therefore *not* by itself a condition
in which DHS-SOM is useful, as long as the stream is stationary and a small chunk
can be buffered for initialization.

### C. Distribution shift

<!-- TABLE_C:begin -->
| model | post-shift mean QE (15..29) | QE @14 (pre-shift) | QE @15 | final QE (@29) | dead % @14 | final dead % | better than SOM forgy (seeds of 10) | selected hyperparameters |
|---|---|---|---|---|---|---|---|---|
| Adaptive-nearest forgy | 0.0238 ± 0.0043 | 0.0241 ± 0.0041 | 0.0270 ± 0.0046 | 0.0233 ± 0.0042 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-nearest far | 0.0238 ± 0.0042 | 0.0240 ± 0.0039 | 0.0271 ± 0.0047 | 0.0233 ± 0.0042 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Batch k-means kmeans++ (oracle re-init) | 0.0241 ± 0.0044 | 0.0245 ± 0.0042 | 0.0254 ± 0.0048 | 0.0239 ± 0.0043 | 0.0 ± 0.0 | 0.0 ± 0.0 | 10 | - |
| Adaptive-all forgy | 0.0244 ± 0.0043 | 0.0239 ± 0.0040 | 0.0320 ± 0.0051 | 0.0234 ± 0.0042 | 0.3 ± 0.8 | 0.0 ± 0.0 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| Adaptive-all far | 0.0246 ± 0.0044 | 0.0241 ± 0.0041 | 0.0330 ± 0.0053 | 0.0233 ± 0.0042 | 0.3 ± 0.8 | 0.3 ± 0.8 | 10 | alpha0=0.125, phi=0.997, beta=0.00502, theta=0.194 |
| SOM random (sigma0=3) | 0.0372 ± 0.0052 | 0.0430 ± 0.0049 | 0.0430 ± 0.0057 | 0.0337 ± 0.0048 | 29.4 ± 2.2 | 29.2 ± 3.1 | 10 | alpha0=0.226 |
| Batch k-means kmeans++ | 0.0490 ± 0.0054 | 0.0245 ± 0.0042 | 0.0709 ± 0.0432 | 0.0473 ± 0.0063 | 0.0 ± 0.0 | 80.8 ± 5.2 | 9 | - |
| SOM random | 0.0526 ± 0.0055 | 0.0526 ± 0.0053 | 0.0535 ± 0.0058 | 0.0522 ± 0.0056 | 86.1 ± 2.5 | 86.9 ± 2.8 | 3 | alpha0=0.125 |
| SOM far | 0.0529 ± 0.0056 | 0.0531 ± 0.0061 | 0.0533 ± 0.0058 | 0.0524 ± 0.0056 | 86.9 ± 2.2 | 87.5 ± 1.9 | 2 | alpha0=0.125 |
| SOM kmeans++ | 0.0530 ± 0.0059 | 0.0246 ± 0.0042 | 0.0538 ± 0.0058 | 0.0528 ± 0.0059 | 0.0 ± 0.0 | 88.9 ± 0.0 | 7 | alpha0=0.0513 |
| SOM forgy | 0.0530 ± 0.0059 | 0.0245 ± 0.0043 | 0.0539 ± 0.0058 | 0.0528 ± 0.0059 | 0.0 ± 0.0 | 88.9 ± 0.0 | - | alpha0=0.0513 |
| DHS-SOM forgy | 0.0530 ± 0.0059 | 0.0258 ± 0.0040 | 0.0539 ± 0.0058 | 0.0528 ± 0.0059 | 0.8 ± 1.3 | 88.9 ± 0.0 | 0 | alpha0=0.0513, phi0=5.18e-05, gamma=1.5 |
| DHS-SOM forgy (gamma=0) | 0.0534 ± 0.0059 | 0.0316 ± 0.0031 | 0.0537 ± 0.0058 | 0.0534 ± 0.0058 | 19.2 ± 9.3 | 88.9 ± 0.0 | 0 | alpha0=0.0637, phi0=2.42e-05 |
| DHS-SOM far | 0.0535 ± 0.0053 | 0.0518 ± 0.0069 | 0.0546 ± 0.0062 | 0.0523 ± 0.0051 | 76.1 ± 11.6 | 81.9 ± 10.7 | 3 | alpha0=0.522, phi0=0.00134, gamma=2.55 |
| DHS-SOM far (gamma=0) | 0.0549 ± 0.0057 | 0.0534 ± 0.0058 | 0.0754 ± 0.0634 | 0.0534 ± 0.0058 | 87.5 ± 1.9 | 88.9 ± 0.0 | 0 | alpha0=0.0637, phi0=2.42e-05 |
<!-- TABLE_C:end -->

![scenario C](results/scenario_C_shift.png)

- **Initialization stops mattering.** Before the shift SOM (forgy) and SOM
  (kmeans++) are at 0% dead; after it they are at 88.9% dead on every seed: each
  new cluster is taken by the single nearest old node, and the other 32 nodes
  never win again. Their post-shift error (0.0530) is the same as that of the
  badly initialized SOMs. Batch k-means that simply continues Lloyd iterations
  has the same problem (80.8% dead).
- **DHS-SOM does not recover either**, and the decay of `phi(p)` is not the
  reason. DHS-SOM (forgy) ends at 88.9% dead with exactly the error of SOM
  (forgy). With `gamma=0` the pull never decays, yet no trial of the search
  improves on the standard SOM: the best one has a negligible pull
  (`phi0 = 2.4e-5`, score 0.0540 vs 0.0536 for SOM (forgy) on the tuning seeds),
  and every trial with `phi0 >= 6e-4` scores between 0.059 and 0.70. A pull toward
  every sample moves the idle nodes to the mean of the four new clusters, where
  they still win nothing, and a strong pull damages the live nodes on top.
- **The adaptive variant recovers completely.** `Adaptive-nearest` is back at 0%
  dead and reaches a post-shift error of 0.0238, better than SOM (forgy) on 10/10
  seeds (-55%) and level with the oracle that re-seeds k-means at the shift
  (0.0241). It needs neither the shift time nor a good initialization (far and
  forgy give the same result).
- The pull mode matters when `phi < 1`: `nearest` improves on the standard SOM for
  every trial with `phi >= 0.03` (scores 0.024–0.047 vs 0.054), whereas `all`
  helps only in some trials with `phi >= 0.5` and matches `nearest` only at
  `phi = 0.997`. Even there `all` recovers more slowly (error at epoch 15:
  0.032–0.033 vs 0.027).
- The SOM with a real neighborhood adapts partially (0.0372, 29.2% dead).

## When is a DHS-type pull useful?

Based on scenarios B and C only:

- **The original DHS-SOM rule: in none of the tested conditions.** In the
  stationary stream (B) it is beaten by a standard SOM initialized on a 64-sample
  chunk, and with that initialization the pull makes results slightly worse. Under
  distribution shift (C) it is indistinguishable from the standard SOM, whether
  the pull decays or not. Its only measurable benefit is relative to a standard
  SOM started from the same bad initialization in a stationary setting (A, B),
  where a better initialization is the simpler fix.
- **A pull gated by win frequency (`AdaptiveDHSSOM`): when the distribution
  changes during training (C).** This is the one condition where no initialization
  can help and a recovery mechanism is required; there the adaptive variant
  more than halves the quantization error of the WTA models, is 36% below the SOM
  with a real neighborhood, and matches an oracle re-initialization. In stationary settings (A, B) its gain over
  Forgy / k-means++ is 3–4%.
- **What makes it work is the gate and the target, not the Hebbian pull as such.**
  The best configuration in every scenario has `phi ≈ 1`, i.e. "move a starved
  node onto a current sample". Gating the original pull by win frequency
  (`pull="all"`, `phi < 1`) is not enough; the starved nodes also have to be sent
  to different places (`pull="nearest"`) or straight onto data (`phi ≈ 1`).

## Known limitations

- One synthetic dataset (8 well-separated clusters in 3-D), one grid size, and one
  kind of shift (abrupt, to a disjoint set of clusters). Gradual drift, overlapping
  clusters and higher dimensions are not tested.
- The search budget is 16 trials per model; the adaptive models have four
  hyperparameters, and only one trial lies near `phi = 1`. The size of the 3–4%
  gain in A and B depends on that single configuration.
- Only quantization error and dead ratio are measured. In the strict-WTA regime
  there is no topological ordering to preserve, so nothing here says how these
  mechanisms interact with a real SOM neighborhood.
- DeSieno's conscience learning and frequency-sensitive competitive learning
  (Ahalt et al. 1990) are discussed but not implemented, so `AdaptiveDHSSOM` is
  not compared against them.
- DHS-SOM is sensitive to `phi0`: the pull is applied once per *sample*, so
  values of a few 1e-3 already raise the error, and values above 1e-2 destroy the
  map (search log in `results/tables.md`).

## References

- D. DeSieno, "Adding a conscience to competitive learning", ICNN 1988.
- S. C. Ahalt, A. K. Krishnamurthy, P. Chen, D. E. Melton, "Competitive learning
  algorithms for vector quantization", Neural Networks 3(3), 1990.
- E. W. Forgy, "Cluster analysis of multivariate data: efficiency versus
  interpretability of classifications", Biometrics 21, 1965.
- D. Arthur, S. Vassilvitskii, "k-means++: the advantages of careful seeding",
  SODA 2007.
