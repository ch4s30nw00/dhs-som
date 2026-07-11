# DHS-SOM: Resolving the Dead Neurons Problem in Kohonen Networks via Dynamic Hebbian Scheduling

NumPy implementation of **DHS-SOM** (Dynamic Hebbian Scheduling Self-Organizing Map),
a Kohonen SOM extension that rescues *dead neurons* — nodes mis-initialized far from
the data distribution that never win the winner-takes-all (WTA) competition and
therefore never receive weight updates (`dw = 0`).

This is not just wasted capacity: dead units shrink the effective codebook, so the
same input space must be quantized by fewer prototypes, which raises the average
quantization error and degrades the precision of the final topological mapping
(DeSieno 1988; Ahalt et al. 1990). Fixing it requires recovering isolated nodes
*without* disrupting the competitive learning that preserves topology — which is
exactly the decoupling DHS-SOM introduces.

## Method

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

Early epochs: `phi(p)` migrates dead neurons back into the data distribution.
Late epochs: `phi(p) -> 0`, so training reverts to pure competitive fine-tuning
and avoids oversmoothing.

## Files

| file | description |
|---|---|
| `som.py` | Standard Kohonen SOM baseline (NumPy) + RGB color clustering demo |
| `dhs_som.py` | `DHSSOM` — subclass of `SOM` overriding only the weight update rule |
| `experiments.py` | Standard SOM vs DHS-SOM comparison under the dead-neuron scenario |

## Run

```bash
python som.py           # baseline demo (10x10 grid, RGB color data)
python experiments.py   # comparison experiment -> comparison.png
```

Requires Python 3.10+, `numpy`, `matplotlib`.

## Experiment setup

Dead neurons are induced deliberately:

- **Mis-initialization** (`init="far"`): 30% of nodes start far outside the data range.
- **Strict WTA regime** (`sigma0=0.8`): only the winner is updated — the classic
  setting of DeSieno (1988) / Ahalt et al. (1990). With wide neighborhoods the
  pathology never manifests, because far nodes get rescued for free through
  their *lattice* neighbors.

Both models share the same seed, so they start from identical weights and see
samples in the same order — the only difference is the update rule.

## Results

6x6 grid, 640 samples (8 noisy RGB color clusters), 30 epochs, `phi0=5e-4`, `gamma=0.5`:

| model | final QE | dead neurons |
|---|---|---|
| Standard SOM | 0.0545 | 77.8% |
| **DHS-SOM** | **0.0491** | **50.0%** |

Consistent across seeds (42 / 7 / 123) and grid sizes (4x4 / 5x5 / 6x6).

![comparison](comparison.png)

Top row: standard SOM — mis-initialized (white) nodes stay frozen for all 30 epochs.
Bottom row: DHS-SOM — the same nodes migrate into the data distribution; some are
captured by clusters and start winning samples.

## Known limitations

- **Hyperparameter sensitivity** (as noted in the paper): `phi` is applied once per
  *sample*, so the effective per-epoch pull is `1-(1-phi)^N`. Too large `phi0`
  (e.g. `1e-3` with N=640) oversmooths the map and *hurts* QE; too small fails to
  rescue anything before the schedule decays. `phi0=5e-4, gamma=0.5` was chosen
  by grid sweep.
- The Hebbian pull drags nodes toward the running data *mean*; a rescued node only
  becomes useful if a cluster captures it on the way. An adaptive, win-frequency-based
  schedule (DeSieno-style conscience) is the natural next step.
