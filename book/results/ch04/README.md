# Chapter 4 · Recorded indirect-encoding experiments

Recorded on **2026-11-30**, Linux x86_64, Rust **1.100.0**. All **20 runs**
completed their declared budgets, and every run improved its training MSE.
The image and HyperNEAT tasks still show substantial variation across seeds.
These are original teaching experiments, not published benchmark reproductions.

## Protocol

The [manifest](manifest.md) was written before evolution. It records all seeds,
search settings, target formulas, background patterns, parameter ordering and
diagnostic accounting. Each run selects the best actually evaluated training
candidate. There is no early stopping, held-out selection or topology penalty.
No settings were changed after observing the smoke check or full results.

| Experiment | Training cases | Final evaluation | Budget per seed |
| --- | --- | --- | ---: |
| Regular CPPN image | 12 × 12 cell centers; radial target | Disjoint 25 × 25 cell centers | 64 candidates × 64 batches = 4,096 calls |
| Less-regular CPPN image | Same grid; radial plus oblique high-frequency target | Disjoint 25 × 25 cell centers | 4,096 calls |
| HyperNEAT | Five input/output positions; geometric linear transform | Nine positions, same target rule | 4,096 calls |
| Attention localization | 16 images, 8 × 8 grayscale; patterned target patch | Same locations, changed nuisance backgrounds | 24 candidates × 64 batches = 1,536 calls |

Every experiment uses seeds **0, 1, 2, 3, 4**. Initialization counts toward the
budget. Initial MSE means the best candidate in the first evaluated batch.
NEAT maximizes `1 / (1 + MSE)`; CMA-ES minimizes MSE directly. Job seeds are
issued but unused by these deterministic evaluators.

The CPPNs have tanh outputs and may acquire sigmoid, Gaussian, sine, linear or
absolute-value hidden nodes. Image inputs are `[x,y]`. HyperNEAT inputs are
connection endpoint coordinates; controller neurons are linear, with threshold
zero and weight scale one. Attention evolves eight Q/K weights and six linear
controller parameters jointly from zero mean and sigma 0.5.

## Results across all five seeds

Lower MSE is better. Ranges are minimum–maximum across seeds, not confidence
intervals. The complete per-seed values and model sizes are in [runs.csv](runs.csv).

| Experiment | Median initial MSE | Median final train MSE | Median test MSE | Test MSE range |
| --- | ---: | ---: | ---: | ---: |
| Regular CPPN | 0.544447 | 0.222854 | 0.225149 | 0.076140–0.312232 |
| Less-regular CPPN | 0.312306 | 0.120615 | 0.121615 | 0.092637–0.198482 |
| HyperNEAT | 0.121219 | 0.038706 | 0.035494 | 0.004956–0.088486 |
| Attention | 0.268847 | 0.000205905 | 0.000205905 | 0.000020653–0.000221068 |

Median **per-seed relative training improvement** is 57.1%, 57.7%, 65.1% and
99.959%, respectively. No success threshold was defined in advance, so the
experiment does not assign a solved-task count.

![Best-so-far training curves for every seed](learning_curves.png)

Each curve shows actual training selection, including initialization. The axes
have task-specific logarithmic MSE ranges; slopes are not comparable compute
costs. An image call and an attention call perform different work.

### Image encoding: structure and remaining errors

![Targets, seed-0 predictions and absolute errors](image_patterns.png)

Both illustrations use **seed 0**, fixed as the display convention before
inspecting the full results. Seed 0 captures much of the radial structure but
misses details; its less-regular prediction retains a broad stripe and misses
the target's fine pattern. The images display these limitations directly.

The 12- and 25-point cell-center coordinates are disjoint. Similar train/test
MSE therefore supports interpolation for these fixed target functions, under
the observed optimization errors. It does not establish generalization to new
images or prove that indirect encoding beats direct encoding.

The less-regular target's radial component is multiplied by 0.65. Its training
target variance is approximately **0.27687**, compared with **0.51135** for the
regular target. This post hoc scale check explains why raw MSE cannot establish
that irregular patterns are easier; the target functions differ in amplitude,
frequency and variance as well as regularity.

### HyperNEAT: resolution transfer

![The seed-0 generated linear transforms at two resolutions](substrate_transfer.png)

The seed-0 CPPN produces 25 weights for the original substrate and 81 for the
larger one, without changing its genotype. All five training x coordinates are
present in the nine-point substrate, and their corresponding weights match
exactly. The underlying target rule is unchanged.

This demonstrates resolution transfer, not adaptation to an unseen task.
Decoder and controller work grow with phenotype size. Seed-0 performance is
better than the across-seed median; all five outcomes remain in the table and
raw data rather than being represented by that illustration alone.

### Attention: a successful but narrow background shift

![Attention localization and coordinate loss under both background conditions](attention_transfer.png)

Every winner selects the target patch in **16/16 images in each condition**:
80/80 training and 80/80 changed-background cases across the five seeds. The
controller receives only the selected normalized center, so selecting the same
correct centers makes training and changed-background coordinate errors equal.
Residual MSE comes from the evolved linear controller's coordinate mapping.

The changed nuisance patterns are a small fixed set. Target shape and locations
are unchanged, there is no episode state, and the controller is not an LSTM.
These results demonstrate this attention bottleneck on this task. They do not
establish broad visual robustness or reproduce CarRacing/VizDoom performance.

## Work accounting

| Work | Training | Final reporting diagnostics |
| --- | ---: | ---: |
| Fitness calls | **69,120** | No optimizer updates |
| CPPN coordinate queries | 6,410,240 | 6,780 |
| HyperNEAT controller calls | 102,400 | 45 |
| Attention selector/controller calls | 122,880 pairs | 160 pairs |

Diagnostics include the final training attention replay and substrate weight
views. They are listed individually in [diagnostics.csv](diagnostics.csv).
The notebook and independent audit perform additional replays outside this
study's budget. No runtime speed comparison is claimed.

## Files and verification

| File | Contents |
| --- | --- |
| [runs.csv](runs.csv) | All 20 initial/final outcomes, budgets and CPPN sizes. |
| [curves.csv](curves.csv) | All 1,280 best-so-far batch measurements. |
| [image_samples.csv](image_samples.csv) | 6,250 target/prediction pairs on the final image grid. |
| [substrate_weights.csv](substrate_weights.csv) | 530 expected/generated weights across both resolutions. |
| [attention_samples.csv](attention_samples.csv) | 160 selected patches and predicted/target coordinates. |
| Winner `*.nodes.csv`, `*.connections.csv`, `*.metadata.txt` | Complete CPPN history, neuron functions, ordering and selected job/batch. |
| Winner `*.parameters.csv`, `*.metadata.txt` | All 14 attention/controller parameters and their ordering. |
| [Validation record](validation/README.md) | Tests, notebook execution, independent replay and preserved historical files. |

The independent Python audit reconstructs all **15 CPPN winners** and **five
attention vectors** without using the Rust inference implementation. The largest
replay/metric discrepancy is **3.33 × 10⁻¹⁶**. It verifies budgets, monotone
curves, exported graphs, sample coverage and diagnostic counts. This strengthens
the numerical checks; it is not validation against a separately maintained
research implementation.

## Reproduce

Run from the repository root, using a new output directory:

```sh
cargo run -p nevo --example ch04_indirect --release --locked -- results/ch04
python scripts/plot_ch04.py --input results/ch04 --output results/ch04
python scripts/audit_ch04.py --input results/ch04 --output results/ch04_audit.json
```

Rust performs all evolution and experiment computation. The plotting script
requires NumPy and Matplotlib; the independent audit uses Python's standard
library. The [Rust notebook](../../../notebooks/ch04_indirect_encodings.ipynb)
replays representative winners and checks them against the committed data.

ES-HyperNEAT, multiagent roles, morphology and the smaller developmental
operations have deterministic examples and semantic tests in this milestone.
Their original maze, cooperative-control, soft-body and other published
evolutionary protocols remain outside this experiment. See [coverage](../../../coverage.md).
