# Chapter 4 · Indirect encodings

An indirect genotype describes a procedure that constructs a phenotype. A small
coordinate network can produce an image, the weights of a much larger controller,
or a voxel body. Reusing that procedure creates regularity and makes resolution a
choice of the decoder.

This companion follows the supplied Chapter 4, printed pages 73–111. The
[source audit](source-audit-ch04.md) records its section mapping, conventions and
remaining scope. The [executed Rust notebook](../notebooks/ch04_indirect_encodings.ipynb)
uses the same public API as the examples.

## Run the examples

```sh
# Small, deterministic examples of the individual building blocks.
cargo run -p nevo --example ch04_encodings --locked

# Installation check: one seed, three batches, eight candidates per batch.
cargo run -p nevo --example ch04_indirect --release --locked -- results/ch04_smoke --smoke

# Recorded protocol: four experiments, five seeds, fixed budgets.
cargo run -p nevo --example ch04_indirect --release --locked -- results/ch04
python scripts/plot_ch04.py --input results/ch04 --output results/ch04
```

The experiment driver refuses a nonempty output directory and writes its
manifest before evolving anything. New runs belong in `results/`; the committed
[results report](results/ch04/README.md) preserves the delivered run.

## The API remains Generate → Evaluate → Select

1. **Generate** produces genotypes: CPPN graphs, DCT coefficients, or controller
   and attention parameters.
2. **Evaluate** develops each genotype, runs its phenotype and returns fitness.
3. **Select** performs all selection and search-state updates.

The decoder is an ordinary function used by the evaluator. There is no additional
mandatory trait, optimizer hierarchy or dependency on a tensor/backend framework.
NEAT evolves a CPPN through `NeatConfig::cppn`; CMA-ES can evolve a fixed vector of
compressed coefficients or attention parameters.

## 1. Development and learning

| Building block | What it does | What the caller supplies |
| --- | --- | --- |
| `reaction_diffusion_step` | One synchronous Euler step of a local reaction law plus periodic diffusion. | Chemical concentrations, reaction law, stable step size and eventual interpretation as a phenotype. |
| `rewrite_lsystem` | Applies all deterministic grammar productions simultaneously. | Axiom, rules, rewrite count and maximum symbol count. |
| `hebbian_step`, `hebbian_update` | Applies `w + alpha * pre * post - beta * w`. | Activations, per-connection rates, episode reset and inheritance policy. |
| `inverse_dct2` | Expands a compact low-frequency block into a dense matrix. | Coefficients, target dimensions and the matrix's role in a controller. |

These primitives have explicit shape, finite-value and growth checks. They do not
constitute a complete genetic regulatory network or cellular-encoding GP system.
The DCT uses an orthonormal basis and top-left coefficient ordering; that ordering
is a declared variant of compressed encoding.

**Learning and inheritance are separate decisions.** A Baldwinian evaluator can
clone a genotype's parameters, learn during evaluation, then score the learned
phenotype while retaining the original genotype. Lamarckian evolution would
explicitly inherit the learned parameters. The current GES contract rejects
modified job inputs: mutating an outstanding input is not a valid shortcut for
Lamarckian inheritance. The example illustrates the distinction; it does not add
a Lamarckian GA.

## 2. CPPNs: evolve a function over coordinates

A compositional pattern-producing network combines neuron functions with
different useful shapes: Gaussian bumps, sine waves, sigmoid transitions and
absolute-value symmetry. Query it at each coordinate to develop the phenotype.

```rust
use nevo::algorithms::{Neat, NeatConfig};

fn main() -> Result<(), nevo::neat::NeatError> {
    let mut config = NeatConfig::cppn(2, 1, 0);
    config.population = 64;
    let _search = Neat::new(config)?;
    Ok(())
}
```

Outputs use tanh. New hidden nodes choose uniformly from sigmoid, Gaussian,
sine, linear and absolute value. The choice is inherited at crossover;
`mutation.new_node_activations` controls the set. Existing node functions do not
mutate in place. Compatibility still uses the existing topology/weight distance.
`NodeActivation::Square` is also available for explicit constructions.

`Genome::set_activation` provides a checked per-node override. Ordinary
`NeatConfig::new` retains the original steepened sigmoid and seeded random draw
order. Activation functions are part of genotype identity, so changing one in an
evaluated job violates the same input-identity rule as changing a weight.

The image experiment fits a radial target and a second target containing an
additional oblique high-frequency component. It trains on a 12 × 12 cell-center
grid and evaluates on a disjoint 25 × 25 cell-center grid. This demonstrates
continuous pattern encoding, not a controlled comparison with direct encoding:
the two target functions also differ in frequency and variance.

## 3. HyperNEAT: generate controller weights

HyperNEAT queries a CPPN with a potential connection's endpoint coordinates:

`[source_x, source_y, target_x, target_y] → weight`

`Substrate` stores layers of coordinates; `LayerMapping` selects CPPN outputs
for each adjacent-layer transition. `Substrate::decode` returns a
`DecodedSubstrate` containing the controller `Genome`, node positions and number
of CPPN queries. Compile and evaluate that controller through the existing
neural API.

Without a link-expression output, a connection exists when the absolute raw
weight exceeds `weight_threshold`. With a link-expression output, its threshold
replaces that magnitude test. Expressed weights are multiplied by `weight_scale`,
without implicit clipping or dead-zone rescaling. Controller activation is a
separate choice from the CPPN's functions. The mandatory controller bias node is
disconnected; CPPN bias does not silently become controller bias.

The experiment evolves a 5-input/5-output geometric linear transform. The same
winner then generates a 9-input/9-output transform. This is **resolution
transfer**: some coordinates are shared and the underlying task is unchanged.
It is not evidence of transfer to an unrelated task. More phenotype connections
also require more decoding and inference work.

### Multiagent policies

Set `agent_coordinate: Some(z)` and give the CPPN one additional input. The same
genotype then produces a controller for each role coordinate. Optional distance,
when enabled, comes before the role input. This is the encoding mechanism of
multiagent HyperNEAT; cooperative performance still requires a team evaluator
and training environment. The example makes role-dependent weights inspectable.

### ES-HyperNEAT

`decode_es_hyperneat` also discovers hidden-node positions and density:

1. Adaptively sample outgoing connection fields with a quadtree.
2. Use descendant-leaf variance to choose extraction resolution.
3. Express connections where the band test detects suitable structure.
4. Expand from newly discovered hidden nodes for the requested number of rounds.
5. Sample incoming output fields and retain input-to-output paths.

Division, extraction variance and band thresholds have distinct meanings. The
implementation follows the original procedures and records its depth convention:
the root is depth zero and sampled leaves never exceed `max_depth`. Node,
connection, query and tree limits bound a decode before pruning.

An ES substrate is a **synchronous recurrent graph**. Current external inputs
are available immediately; hidden/output sources use their previous tick values.
Thus an input–hidden–output path takes two ticks, even without a cycle. Reset
the controller between episodes. The analytical example and tests make this
delay explicit; no hidden settling iterations are performed.

## 4. Bodies and hypernetworks

`decode_voxels` queries `[x, y, z, radius]` and uses five outputs: occupancy and
four material scores. It retains the six-connected occupied component nearest
the origin. An empty body is valid; ties and sample order are deterministic.
The labels describe soft, rigid, active and counterphase materials. The decoder
does not simulate their mechanics or evolve locomotion.

A general hypernetwork already composes from existing types: an `Mlp` takes a
conditioning code, outputs a parameter vector, and that vector constructs the
target `Mlp` or `RnnCell`. A dynamic hypernetwork repeats this process during
execution while the caller retains recurrent state. No special trait is needed
to express this relationship. Differentiable pattern-producing network training
and a general automatic-differentiation system remain outside this milestone.

## 5. AttentionAgent: retrieve locations, then act

The new attention bottleneck follows this sequence:

1. `image_patches` flattens valid HWC patches.
2. `AttentionSelector` projects each patch into query and key vectors.
3. Row softmax converts scaled query/key scores into votes.
4. **Column sums** measure how much attention each patch receives.
5. Top-K patch centers become normalized controller inputs through
   `ImagePatches::selected_centers`.

The selector contains Q/K weights, with no value projection or biases. Projection
width determines the square-root scale. Ties select lower original patch indices.
The full attention matrix remains inspectable and has quadratic token-count cost.

Figure 4.19's row-sum caption conflicts with the surrounding description: every
softmax row already sums to one. The implementation uses column sums, consistent
with the original authors' explanation. See the [source audit](source-audit-ch04.md).

Our experiment evolves 14 parameters with CMA-ES: eight Q/K coefficients and a
six-parameter linear controller. It localizes one patterned 2 × 2 patch in an
8 × 8 grayscale image, then tests changed nuisance backgrounds. The target's
locations are shared across conditions. This is an AttentionAgent-style toy
task; it does not reproduce the paper's recurrent game agents.

## What the recorded results establish

The [results report](results/ch04/README.md) shows all five declared seeds,
initial and final training loss, held-out loss, model size and complete winner
exports. Training never reads held-out results. Diagnostic queries are counted
separately from fitness evaluations, and no run is stopped for early success.

The later [direct-versus-indirect study](ch04_comparison.md) compares direct
weights and a fixed CPPN under CMA-ES, alongside CPPN-NEAT. It adds bilinear
transfer baselines, new-coordinate error, and genotype/cost measurements.
Its [separate results](results/ch04_comparison/README.md) retain all 60 runs;
the November 30 records and notebook outputs remain unchanged.

The numerical tests establish invariants and known values. Criterion measures
decoder costs separately from evolutionary search quality. Neither establishes
a research reproduction or a general algorithm ranking. Full published
locomotion, cooperative control, maze and game experiments remain future work.

## References

- Supplied Chapter 4, `ne_book-4(1).pdf`, pp. 73–111; reviewed 2026-11-30.
- [Book website](https://neuroevolutionbook.com/)
- [ES-HyperNEAT primary paper record](https://stars.library.ucf.edu/facultybib2010/3197/)
- [AttentionAgent: original authors' explanation and demonstrations](https://attentionagent.github.io/)
- [Full section-by-section source audit](source-audit-ch04.md)
