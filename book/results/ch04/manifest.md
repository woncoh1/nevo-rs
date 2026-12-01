# Chapter 4: indirect encoding toy protocol v1

- Smoke only: false
- Seeds: [0, 1, 2, 3, 4]
- Batches: 64
- NEAT fitness calls per seed/experiment: 4096 (including initialization).
- Attention fitness calls per seed: 1536 (including initialization).

## Common rules

Run all complete batches. No early stopping, topology penalty, held-out selection,
or held-out tuning. Select the best actually evaluated training candidate; exact
ties retain the earlier candidate. Every candidate sees the same deterministic
training cases. Evaluation job seeds are issued but unused by these deterministic
evaluators. NEAT maximizes 1/(1+MSE); CMA-ES minimizes MSE. Initial MSE is the best
candidate in the first evaluated batch, not a separately evaluated initial mean.
Curves show best-so-far training MSE after Select. Final training MSE comes from
the stored winning fitness, without an additional training fitness call.
Numerical errors abort the run; no undisclosed finite penalty is substituted.
These are small representation experiments, not reproductions of physics/game
benchmarks. Smoke output checks wiring and must not be used as performance evidence.

## CPPN image fitting

Inputs [x,y], one tanh output, bias supplied by the CPPN. Let r=sqrt(x*x+y*y).
cppn_regular target: tanh(1.5*sin(4*r)).
cppn_less_regular target: 0.65*regular + 0.35*sin(13*x+7*y).
Both targets lie in [-1,1]. Training: all 12x12 cell centers in [-1,1]^2.
Final test: all 25x25 cell centers, disjoint from training.
Coordinate at index i of side n is -1 + 2*(i+0.5)/n; columns give x, rows give y.
MSE averages all pixels. Each fitness call executes 144 CPPN queries. Each final
image executes 625 diagnostic queries. image_samples.csv contains the final test
image, with zero-based rows/columns. No training/test pixels are sampled randomly.

## HyperNEAT linear transform

Two substrate layers, each with five training nodes; final resolution transfer
uses nine nodes per layer. x=-1+2*i/(n-1), input y=-1, output y=+1. Four CPPN
inputs are [source_x,source_y,target_x,target_y]; no distance or agent coordinate.
One output mapping: weight_output=0, expression_output=None. Desired connection
weight is 0.8*exp(-3*(source_x-target_x)^2). Substrate outputs are linear with no
connected bias. Weight threshold 0 and scale 1, without normalization/clipping.
Each training fitness decodes 25 weights, then evaluates all five input basis
vectors. MSE averages the 25 output values against the target linear transform.
The nine-node test uses all nine basis vectors. This is resolution transfer on
the same target rule, not held-out-task generalization; original coordinates
are included in the denser substrate. Final weight views decode five and nine
nodes separately. Exported source/target columns are zero-based layer indices.

## Attention patch localization

Sixteen deterministic 8x8 one-channel images: target visits each of 16 patches.
Extract 2x2 patches at stride 2, without padding or pixel normalization.
Target patch in row-major order: [1,0,0,1]. Other patches use nuisance pattern
(sample + 3*patch_index) modulo 4. Training patterns are [0.15,0.15,0.15,0.15],
[0.4,0.4,0.1,0.1], [0.4,0.1,0.4,0.1], [0.1,0.4,0.4,0.1].
Final changed-background patterns are [0.65,0.65,0.65,0.65],
[0.75,0.75,0.45,0.45], [0.75,0.45,0.75,0.45], [0.45,0.75,0.75,0.45].
Target shape and locations remain fixed. Changed-background cases are evaluated
only after evolution. Q/K width=4, projection width=1, no projection biases,
column-sum attention importance, top-1 patch, ties by ascending patch index.
Retrieve only its normalized [row,column] center: 2*pixel_index/7-1. The controller
is Mlp [2,2] with Identity output, six parameters (two weights and bias per output).
All 14 parameters evolve jointly: eight Q/K weights followed by six controller
parameters. Initial mean is all zero; sigma=0.5. No controller or selector is
warm-started. Each fitness evaluates all 16 images; MSE averages 32 coordinate
errors. No image content is passed directly to the controller. No episode state.
Attention sample target/predicted coordinates are normalized, not pixel indices.
Conditions are train and changed_background; selected_patch is zero-based 0..15.

## Exports and diagnostic accounting

The winner is exported per experiment/seed. Node rows include every historical
hidden node; connection rows include disabled genes. Node activation names are
exact enum labels, blank for input/bias. Inputs and outputs are ordered by
ascending ID. Decimal float strings preserve round-trip values. Metadata records
mode, selected job/batch, training MSE and execution/parameter ordering.
runs.csv connections counts enabled CPPN connections; attention has no evolved
topology, so its hidden_nodes/connections fields are blank. Its controller has
four weights and two biases, in addition to the eight selector weights.
diagnostics.csv records final visualization/replay work separately from fitness
calls: image CPPN queries, substrate decodes and basis-vector controller calls,
and attention selection/controller calls (including final training replay).
No diagnostic call updates the optimizer or counts toward its training budget.
No runtime measurements are reported; this is not a speed comparison.

## Exact search and decoder configurations

Configurations below use seed 0; each independent run substitutes its listed
seed. Image inputs=2; HyperNEAT inputs=4. All other settings are shown explicitly.
The five function choices apply only when a new node is added. Functions are
inherited in crossover, not mutated in place. Compatibility ignores functions.

```text
Image NEAT: NeatConfig {
    inputs: 2,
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
HyperNEAT NEAT: NeatConfig {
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
HyperNEAT decoder: HyperneatConfig {
    weight_threshold: 0.0,
    expression_threshold: 0.0,
    weight_scale: 1.0,
    activation: Linear,
    include_distance: false,
    agent_coordinate: None,
    max_nodes: 10000,
    max_connections: 100000,
    max_queries: 1000000,
}
Attention CMA-ES: CmaEsConfig {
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
    ],
    sigma: 0.5,
    population: 24,
    objective: Minimize,
    seed: 0,
}
```
