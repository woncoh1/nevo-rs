# Chapter 4 · Direct versus indirect encoding

This original matrix-fitting study asks when an indirect representation helps
accuracy, compactness, computation or resolution transfer. The
[November 30 study](results/ch04/README.md) established transfer from five to
nine nodes per layer; it did not compare against direct encoding. Its files
remain unchanged. This protocol is written to each new output directory before
any search starts. It is a teaching experiment, not a published benchmark reproduction.

## Matched comparison

| Method | Genotype | Search |
| --- | --- | --- |
| `direct_cma` | One latent scalar per connection; decoded with `tanh` | CMA-ES |
| `cppn_cma` | Fixed CPPN with 25 connection weights | CMA-ES |
| `cppn_neat` | Evolving CPPN graph, including disabled historical genes | NEAT |

Train each method separately at **5 and 9 nodes per layer**, using seeds
**0–4**, population **64**, and **64 complete batches**: **4,096 fitness calls**
per run, initialization included. Two targets give **60 runs / 245,760 calls**.
Every method sees the same deterministic target matrix. Job evaluation seeds
are unused. Seed numbers identify paired runs, not identical perturbations
across different representations. Method order rotates by seed, target and size.

Both CMA runs start from zero mean, sigma **0.5**, identity covariance, and
minimize MSE with the same population and positive-recombination implementation.
At size 5 they both have 25 parameters. At size 9 direct encoding has 81.
Dimension-dependent adaptation constants, the search landscape and initial
phenotype distributions still differ. CPPN-NEAT uses `NeatConfig::cppn(4, 1,
seed)` with population 64 and maximizes `1 / (1 + MSE)`; its other defaults are
recorded in the run manifest. It compares the complete topology-evolving
pipeline, rather than isolating representation under the same optimizer.

There is no early stopping, restart, complexity penalty or test-based selection.
Keep the best actually evaluated training candidate; exact score ties retain
the earliest candidate. Record the first evaluation reaching training normalized
MSE **≤ 0.01**, then continue to the fixed budget. An empty first-hit field means
the threshold was never reached. Numerical errors stop the study explicitly.
Smoke mode runs the same conditions with seed 0, population 8 and three batches;
its measurements check wiring and are not study results.

## Targets and phenotype

Both layers place nodes at `x(i,n) = -1 + 2*i/(n-1)`. Input y is −1; output y is
+1. The target connection from source x-coordinate `s` to target coordinate `t` is:

- **Regular:** `0.8 * exp(-3 * (s-t)^2)`, unchanged from the earlier experiment.
- **Oscillatory:** `0.4 + 0.4 * sin(7*s+3*t) * cos(5*t-2*s)`.

These are continuous rules shared across every resolution, with the same
allowed target range `[0, 0.8]`. Their variances differ. Report MSE and
**NMSE = MSE / target population variance** on the corresponding grid; NMSE 1
is the best constant predictor on that grid. Do not infer relative task
difficulty from cross-target raw MSE. The oscillatory task is still structured;
it is not a random or universally difficult target.

All methods decode weights in `[-1, 1]`, store them in source-major order, and
use the same dense linear controller without bias. Fitness is mean squared
connection error, equivalent to averaging all output errors over all one-hot
input vectors. This isolates matrix fitting; it does not measure agent control.
Training computes that equivalent matrix loss without extra controller calls.

The fixed CPPN has four inputs `[s, -1, t, 1]`, four hidden nodes with functions
**Gaussian, sine, linear, absolute value**, and one tanh output. Each hidden node
receives four input weights and a bias; the output receives four hidden weights
and a bias. These 25 weights are the CMA vector: four five-element hidden rows,
then the five-element output row. Node IDs are inputs 0–3, bias 4, output 5,
hidden 6–9; innovations follow vector order. The architecture is fixed before
running either mode. The fixed and evolving CPPNs both use the public
`Substrate::decode`, with threshold zero, scale one, linear controller activation,
and no link-expression output, distance input or role coordinate.
The constant y inputs make some coefficients redundant with bias; 25 is a
stored-scalar count, not 25 independent functional degrees of freedom.

## Resolution transfer and scalability

Evaluate each selected winner at its training size and every larger size in
**5, 9, 17, 33**, with **no additional optimization**. CPPNs query the larger
substrate using the same genotype. Direct encoding bilinearly interpolates its
**learned decoded weight matrix**, without consulting test targets. Interpolation
preserves the learned values at the nested original coordinates.

Report full-grid MSE/NMSE and MSE on **new coordinate pairs only**. A pair is new
when at least one endpoint was absent during training. For 5→9/17/33, there are
56/264/1,064 new pairs. Matching training coordinates is not evidence of unseen
transfer. Separately, interpolate the exact training target matrix as an
**oracle diagnostic** of interpolation bias, not an evolved competitor or a
general lower bound on transfer error.

Separate training at size 9 from transfer of size-5 winners to size 9. Measure
training scaling only at 5 and 9; 17 and 33 are transfer/decode/inference
measurements. Full-covariance CMA-ES has quadratic state and cubic per-batch
factorization cost in genotype dimension; this study does not extrapolate
large-resolution training performance from two measured sizes.

## Cost and size accounting

Record all scalar genotype parameters and CPPN node/connection counts, including
disabled NEAT genes. Fixed CPPN topology/functions are shared architecture;
NEAT topology/functions are part of each genotype. These counts are not heap or
serialized-byte measurements. Dense phenotype weights are reported separately:
25, 81, 289 and 1,089 across the four resolutions.

Training seconds sum timed Generate, Evaluate and Select phases, excluding
optimizer construction, CSV writes, exports and final diagnostics. Evaluation
includes decoding, matrix loss and reporting bookkeeping. Optimizer seconds
include generation and selection, including CMA covariance work. Equal fitness
budgets do not imply equal time or computation. Record decoded weight values
and CPPN coordinate queries; each CPPN fitness call queries `n*n` coordinates.

For every final model/resolution, separately time complete genotype-to-dense-
weights decoding and common dense controller inference. Decoding includes
compilation, substrate graph construction/extraction, and, for the fixed CPPN,
construction of its graph from the parameter vector. Direct transfer includes
tanh decoding and bilinear interpolation. After one warm-up, report the median
of five repeat means, with 10 decodes or 100 forward calls per repeat. Inputs
to the timing controller are the coordinate vector; inputs and outputs pass
through `black_box`. Smoke mode uses three repeats with 1/5 calls. These short
same-process measurements are descriptive, not isolated Criterion benchmarks
or timing assertions. No other build or study runs concurrently during timing.

One additional decode computes each final loss. Thus diagnostic CPPN queries
per model/resolution are `(2 + repeats*decode_iterations) * n*n`; direct uses
zero CPPN queries. Diagnostic controller calls are `1 + repeats*inference_iterations`.
Independent Python replay is additional validation work outside these counts.

## Reproduce and inspect

From the repository root, choose fresh output directories:

```sh
cargo run -p nevo --example ch04_compare --release --locked -- results/ch04_comparison
python scripts/report_ch04_comparison.py --input results/ch04_comparison --output results/ch04_comparison_report
```

Use `--smoke` on the Rust command for a small end-to-end check. The program
rejects a nonempty output directory. `manifest.json` records budgets and timing
repetitions; `manifest.md` preserves this protocol and exact search settings.
CSV files contain every run, curve, transfer result, oracle diagnostic and
complete winner vector/graph. The Python standard-library report independently
replays winners and recomputes metrics before writing summary tables.

Five seeds support descriptive medians, ranges and paired outcomes, not a broad
superiority claim. Report every run, including failure to reach the threshold.
Historical measurements, this executed study, and any proposed future study
must remain distinguishable. No hyperparameters are tuned using transfer error.

## Executed configuration

The adjacent JSON declares this run's mode and budgets. The configurations below use seed 0; other runs substitute their declared seed.

```text
Direct CMA (5 nodes): CmaEsConfig {
    initial_mean: [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    sigma: 0.5,
    population: 64,
    objective: Minimize,
    seed: 0,
}
Direct CMA (9 nodes): CmaEsConfig {
    initial_mean: [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    sigma: 0.5,
    population: 64,
    objective: Minimize,
    seed: 0,
}
Fixed CPPN CMA: CmaEsConfig {
    initial_mean: [
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
    ],
    sigma: 0.5,
    population: 64,
    objective: Minimize,
    seed: 0,
}
CPPN-NEAT: NeatConfig {
    inputs: 4,
    outputs: 1,
    output_activation: Tanh,
    mode: FeedForward,
    population: 64,
    seed: 0,
    mutation: MutationConfig {
        weight_probability: 0.8,
        perturb_probability: 0.9,
        perturb_bound: 0.5,
        weight_bound: 1.0,
        add_node_probability: 0.03,
        add_connection_probability: 0.05,
        new_node_activations: [
            Sigmoid,
            Gaussian,
            Sine,
            Linear,
            Absolute,
        ],
    },
    compatibility: CompatibilityConfig {
        excess: 1.0,
        disjoint: 1.0,
        weight: 0.4,
        small_genome_threshold: 20,
    },
    compatibility_threshold: 3.0,
    crossover_probability: 0.75,
    disable_probability: 0.75,
    interspecies_mating_probability: 0.001,
    survival_fraction: 0.2,
    stagnation_generations: 15,
    champion_min_offspring: 5,
}
```
