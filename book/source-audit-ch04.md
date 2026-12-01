# Source audit: Chapter 4

**Reviewed 2026-11-30.** The supplied `ne_book-4(1).pdf`, *Indirect Encodings*,
was read in full: 40 PDF pages, printed pp.73–112, with p.112 blank. Decisive
equations and figures were inspected visually. This audit maps that supplied
edition to the implementation; it does not assume the public website serves
identical pages. The repository contains original explanations and code, not
the PDF, extracted textbook text, or reproduced figures.

## Section-to-API map

New representation functions below are in `nevo::indirect`. Existing search,
graph, encoding, and learning APIs retain their respective modules.

| Printed reference | Public API or implementation | Boundary |
| --- | --- | --- |
| §4.1, pp.73–75 | Existing GES interfaces; explicit genotype-to-phenotype decoding | Motivation and composition, without another required trait. |
| §4.2.1, pp.75–77, Eq.4.1 | `reaction_diffusion_step` | Numerical reaction–diffusion primitive; no complete GRN or neural-growth model. |
| §4.2.2, pp.77–81 | `rewrite_lsystem`; existing `encoding::{SeedGenome, SeededEncoding}` and `algorithms::DeepGa` | Deterministic parallel grammar rewriting and mutation-seed histories; full Cellular Encoding remains absent. |
| §4.2.3, pp.81–85, Eq.4.2 | `hebbian_step`, `hebbian_update`; existing `nn::Mlp::train_step` | Local plasticity and learning operations; inheritance policy belongs to the caller. |
| §4.3, pp.85–86 | CPPN evaluation inside a problem evaluator | A generator produces another representation; decoding alone performs no search. |
| §4.3.1, pp.86–90 | `algorithms::NeatConfig::cppn`; `neat::{Genome, NodeActivation}` | CPPN topology/weight evolution through the existing NEAT engine. |
| §4.3.2, pp.90–91 | `decode_voxels`, `VoxelGrid`, `Material` | Occupancy/material decoding and connected-component retention; no soft-body physics. |
| §4.3.3, pp.91–95 | `Substrate::decode`, `LayerMapping`, `HyperneatConfig` | Adjacent-layer HyperNEAT with magnitude or link-expression gates; no dedicated HybrID search driver. |
| §4.3.4, pp.95–98 | `HyperneatConfig::agent_coordinate` | Role-conditioned controller generation; no predator–prey simulator or evolved team study. |
| §4.3.5, pp.98–101 | `decode_es_hyperneat`, `EsHyperneatConfig` | Adaptive placement, connectivity, and pruning; explicit bounded implementation. |
| §4.3.6, pp.101–104 | `inverse_dct2`; existing `nn::{Mlp, RnnCell}` composition | General/dynamic forward hypernetworks and DCT decoding; no end-to-end hypernetwork gradient training or DPPN framework. |
| §§4.4.1–4.4.2, pp.104–106 | Existing `nn::scaled_dot_product_attention`; new `AttentionSelector` | General checked Q/K/V attention and a separate Q/K-only selection mechanism. |
| §4.4.3, pp.106–110 | `image_patches`, `ImagePatches::selected_centers`, `AttentionSelector`; `CmaEs` with `Mlp` | An evolvable attention/controller composition demonstrated on an original localization task. |
| §4.5, p.111 | Companion explanations | Review questions introduce no additional algorithm. |

## Development and learning conventions

`reaction_diffusion_step` uses synchronous explicit Euler integration on a
periodic, two-dimensional unit grid with a five-point Laplacian. Each chemical
has its own nonnegative diffusion coefficient. The caller supplies the reaction
law and positive time step, and is responsible for stability. Concentrations
are not clipped; finite output alone does not establish numerical stability.

L-system productions apply simultaneously to the previous generation. Unmatched
symbols pass through, duplicate productions are rejected, and the expansion
limit counts Unicode scalar values, including the axiom and intermediate stages.
The primitive does not interpret symbols as cells, neural connections, or turtle
graphics. Seed histories implement another representation discussed in §4.2.2;
they do not by themselves create structural regularity or developmental growth.

The Hebbian update is `w_new = w_old + alpha * pre * post - beta * w_old`.
Vector updates use one aligned entry per connection and commit only after all
entries succeed. Callers choose activation timing, episode resets, and whether
learned weights are inherited. Baldwinian evaluation leaves the inherited
genotype unchanged; Lamarckian search must explicitly incorporate learned
parameters into its next search state. Calling `Mlp::train_step` alone does not
establish either policy. Mutating an issued job violates the existing GES contract.

`inverse_dct2` uses orthonormal bases and a row-major top-left coefficient block;
omitted frequencies are zero. This declared ordering is a reusable compressed
decoder, not the complete optimization protocol of Compressed Network Search.

`ch04_encodings` demonstrates an `Mlp` generating a target MLP's parameters and
a dynamic generator rebuilding `RnnCell` weights from previous state. These are
executable forward compositions; gradient training through the generator and
target together remains outside scope.

## CPPNs and generated substrates

CPPNs reuse NEAT's historical genes, mutation, species, and selection. The preset
uses tanh outputs and uniformly selects sigmoid, Gaussian, sine, linear, or
absolute value for each newly inserted hidden node. Existing functions are
inherited, not mutated in place; compatibility still measures topology/weights.
The sigmoid is `1/(1+exp(-4.9*x))`, Gaussian is `exp(-x*x)`, and sine uses radians.
Function overrides participate in genotype identity. Default ordinary NEAT keeps
its sigmoid behavior and random draw order.

Fixed HyperNEAT queries `[source_x, source_y, target_x, target_y]`, optionally
followed by distance and one agent-role coordinate. `LayerMapping` distinguishes
layer transitions through CPPN output channels. Expressed weights are multiplied
by the configured scale without dead-zone rescaling. The controller bias is
disconnected; it is distinct from the CPPN's own bias. Graph identities are local
to each decode, rather than shared historical innovations between phenotypes.

Voxel output 0 gates occupancy; outputs 1–4 choose Soft, Rigid, Active, or
Counterphase, with the first maximum winning ties. Sampling spans `[-1,1]`;
the retained six-connected component contains the occupied sample nearest the
origin. These conventions resolve choices left unspecified by the chapter.
Actuation labels do not implement either the counterphase prose or the differing
frequencies mentioned in Figure 4.10's caption as a physical simulation.

## ES-HyperNEAT decisions

The decoder follows Risi and Stanley's division, extraction, and discovery
procedures, checked against the [author's thesis appendix][thesis]. ES means
*Evolvable Substrate*. Root depth is zero: minimum leaf depth two gives a 4×4
sample grid. Division uses newly sampled child variance; extraction uses the
population variance of all descendant leaves, with each leaf weighted equally.
Separate division, variance, and band thresholds all use strict `>` comparisons.

Band probes use the parent region's half-width and may extend beyond `[-1,1]`.
The band value is `max(min(left,right), min(top,bottom))`, using absolute weight
differences. Input slices discover hidden nodes, subsequent rounds explore only
new hidden nodes, and incoming output slices connect existing hidden nodes.
Hidden nodes must have paths from an input and to an output; external nodes stay
even when disconnected. Budgets count queries, tree nodes, graph nodes, and
connections before pruning. Returned controllers use the library's explicit
synchronous recurrence and require episode resets; no implicit relaxation is
performed. These choices do not reproduce the paper's exact experimental setup.
Figure 4.15 and p.101 disagree on a reported connection count (356 versus 256);
neither number is treated as a local result or correctness target.

## Attention equations and experimental scope

Figure 4.19 (p.108) says to sum each row for patch importance. Row softmax makes
every row sum to one, so the implementation follows the surrounding §4.4.3 prose:
`importance[j] = sum_i A[i][j]`. Rows cast votes; columns receive them. This also
matches the [original authors' explanation][attention]. The selector uses no V
projection, chooses top-K with input-index ties, and exposes the attention matrix.
Patch width is `C*M*M`; the later `d_in=3` statement applies only to RGB pixels.

Scaling follows Eq.4.3's `sqrt(projected_width)`. Eq.4.4 prints `Xq*Wv` in a
discussion including cross-attention; general cross-attention values must align
with keys. The new selector is self-attention, while the existing Q/K/V operation
already checks key/value row alignment. Compact projection parameters do not
remove the attention matrix's quadratic storage cost.

`ch04_indirect` evolves CPPNs for image fitting and a generated linear transform,
and jointly evolves an attention selector and controller with CMA-ES. Analytical
CPPNs in examples and tests show decoding properties, not learning or task performance.
Multiagent, voxel, and ES decoders therefore have implementation
coverage without a claimed evolved-agent benchmark. Results require their own
recorded budgets, seeds, and protocols; this audit makes no performance claim.

Full Cellular Encoding, chemical/Boolean GRNs, DPPN, dedicated HybrID experiments,
and general gradient-trained dynamic hypernetworks remain future work. So do the
published soft-robot, checkers, quadruped, predator–prey, maze/food, CarRacing, and
VizDoom reproductions. The chapter's 64×64 image statement differs from the
[AttentionAgent study][attention-paper]'s 96×96 protocol described by its authors;
the native localization example declares its own image and controller settings.

Sources: the supplied PDF; [book website][book]; [ES-HyperNEAT paper record][es-paper]; [author thesis][thesis];
[AttentionAgent author project][attention] and [paper][attention-paper].

[book]: https://neuroevolutionbook.com/
[es-paper]: https://stars.library.ucf.edu/facultybib2010/3197/
[thesis]: https://sebastianrisi.com/wp-content/uploads/risi_PhD.pdf
[attention]: https://attentionagent.github.io/
[attention-paper]: https://arxiv.org/abs/2003.08165
