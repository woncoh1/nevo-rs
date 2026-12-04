# Chapter 4: direct versus indirect encoding

Executed: **60 runs**, **5 seeds** per condition, **4,096 evaluations** per run.

All tables use medians across the declared seeds unless stated otherwise. Lower error is better. This experiment fits a linear weight matrix; it is not a control-task benchmark.

## Training accuracy and cost

| Target | Nodes/layer | Method | MSE | NMSE | Threshold hits | Hit evals | GES seconds | Scalar genes | Nodes / links |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| regular | 5 | Direct + CMA-ES | 0.00152754 | 0.0170467 | 1/5 | 4083 | 0.0135245 | 25 | 0 / 0 |
| regular | 5 | Fixed CPPN + CMA-ES | 0.0157314 | 0.175556 | 0/5 | — | 0.0753972 | 25 | 10 / 25 |
| regular | 5 | CPPN-NEAT | 0.0387058 | 0.431941 | 0/5 | — | 0.165853 | 13 | 8 / 13 |
| regular | 9 | Direct + CMA-ES | 0.0357007 | 0.404546 | 0/5 | — | 0.100753 | 81 | 0 / 0 |
| regular | 9 | Fixed CPPN + CMA-ES | 0.0179798 | 0.20374 | 0/5 | — | 0.134249 | 25 | 10 / 25 |
| regular | 9 | CPPN-NEAT | 0.0736792 | 0.834904 | 0/5 | — | 0.214148 | 11 | 8 / 11 |
| oscillatory | 5 | Direct + CMA-ES | 0.0546446 | 1.50268 | 0/5 | — | 0.0142026 | 25 | 0 / 0 |
| oscillatory | 5 | Fixed CPPN + CMA-ES | 0.0334605 | 0.920134 | 0/5 | — | 0.076718 | 25 | 10 / 25 |
| oscillatory | 5 | CPPN-NEAT | 0.0354007 | 0.973486 | 0/5 | — | 0.15736 | 13 | 9 / 13 |
| oscillatory | 9 | Direct + CMA-ES | 0.0480433 | 1.15849 | 0/5 | — | 0.101197 | 81 | 0 / 0 |
| oscillatory | 9 | Fixed CPPN + CMA-ES | 0.041372 | 0.997625 | 0/5 | — | 0.126632 | 25 | 10 / 25 |
| oscillatory | 9 | CPPN-NEAT | 0.0419475 | 1.0115 | 0/5 | — | 0.210545 | 12 | 8 / 12 |

NMSE is MSE divided by target variance on that grid. The threshold is training NMSE ≤ 0.01; all runs continue to the full budget. Hit evals is the median first-hit evaluation among hits only; a dash means no hits. Scalar genes include disabled NEAT connection genes; nodes and links report graph metadata separately. These counts are not heap-byte estimates.

## Transfer without further training

Direct winners use bilinear interpolation of their learned, tanh-decoded weights. CPPNs are sampled at the new coordinates. Rows at the training resolution are replay checks, not transfer claims. The 5-, 9-, 17- and 33-node layers require 25, 81, 289 and 1,089 dense phenotype weights. Each transferred winner retains its original genotype; interpolation is also an indirect expansion rule.

| Target | Train → test nodes/layer | Method | MSE | MSE range | New-pair MSE | Decode µs | Inference µs |
| --- | --- | --- | ---: | --- | ---: | ---: | ---: |
| regular | 5 → 9 | Direct + CMA-ES | 0.00443981 | 0.00416153–0.00498319 | 0.00576161 | 0.958 | 0.0682 |
| regular | 5 → 9 | Fixed CPPN + CMA-ES | 0.0136586 | 0.00173423–0.0220729 | 0.0132151 | 27.0691 | 0.05881 |
| regular | 5 → 9 | CPPN-NEAT | 0.0354942 | 0.00495569–0.0884856 | 0.0340605 | 20.207 | 0.06767 |
| regular | 5 → 17 | Direct + CMA-ES | 0.00522902 | 0.00474093–0.00572631 | 0.00557954 | 2.8418 | 0.21929 |
| regular | 5 → 17 | Fixed CPPN + CMA-ES | 0.0138407 | 0.00178481–0.0222362 | 0.0137638 | 80.5943 | 0.18316 |
| regular | 5 → 17 | CPPN-NEAT | 0.0345422 | 0.00460079–0.0888045 | 0.0341479 | 71.2004 | 0.18542 |
| regular | 5 → 33 | Direct + CMA-ES | 0.00556423 | 0.00501093–0.00615745 | 0.00565908 | 9.7465 | 0.58903 |
| regular | 5 → 33 | Fixed CPPN + CMA-ES | 0.0139838 | 0.00180949–0.0223083 | 0.0139681 | 380.001 | 0.75012 |
| regular | 5 → 33 | CPPN-NEAT | 0.0341317 | 0.00442139–0.0890843 | 0.0340242 | 353.99 | 0.60542 |
| regular | 9 → 17 | Direct + CMA-ES | 0.0214042 | 0.0126664–0.0312933 | 0.0158369 | 3.4916 | 0.19264 |
| regular | 9 → 17 | Fixed CPPN + CMA-ES | 0.0175522 | 0.00237529–0.0195908 | 0.0173858 | 81.0698 | 0.18211 |
| regular | 9 → 17 | CPPN-NEAT | 0.0713626 | 0.0537127–0.0888458 | 0.0704605 | 73.4262 | 0.18483 |
| regular | 9 → 33 | Direct + CMA-ES | 0.0175636 | 0.0113758–0.0273685 | 0.0161061 | 11.1834 | 0.77662 |
| regular | 9 → 33 | Fixed CPPN + CMA-ES | 0.0172776 | 0.00235725–0.0190463 | 0.0172212 | 381.817 | 0.58854 |
| regular | 9 → 33 | CPPN-NEAT | 0.0702785 | 0.053672–0.0891388 | 0.0700052 | 364.602 | 0.58755 |
| oscillatory | 5 → 9 | Direct + CMA-ES | 0.0994421 | 0.0484556–0.103102 | 0.107054 | 0.9753 | 0.06783 |
| oscillatory | 5 → 9 | Fixed CPPN + CMA-ES | 0.043201 | 0.0422099–0.044076 | 0.0477367 | 24.5327 | 0.05771 |
| oscillatory | 5 → 9 | CPPN-NEAT | 0.0420911 | 0.0414244–0.0426533 | 0.0451921 | 21.4905 | 0.06766 |
| oscillatory | 5 → 17 | Direct + CMA-ES | 0.0927509 | 0.0498989–0.0990881 | 0.0933531 | 2.8572 | 0.2167 |
| oscillatory | 5 → 17 | Fixed CPPN + CMA-ES | 0.0430747 | 0.0419068–0.0439141 | 0.0439852 | 77.7291 | 0.18484 |
| oscillatory | 5 → 17 | CPPN-NEAT | 0.0417513 | 0.0408367–0.0424593 | 0.042377 | 69.3976 | 0.18119 |
| oscillatory | 5 → 33 | Direct + CMA-ES | 0.0904627 | 0.050552–0.098884 | 0.0905583 | 9.7327 | 0.75162 |
| oscillatory | 5 → 33 | Fixed CPPN + CMA-ES | 0.0430568 | 0.0418697–0.0439686 | 0.0432822 | 364.665 | 0.69046 |
| oscillatory | 5 → 33 | CPPN-NEAT | 0.0417004 | 0.0407047–0.0424653 | 0.0418545 | 366.128 | 0.58806 |
| oscillatory | 9 → 17 | Direct + CMA-ES | 0.0336431 | 0.023358–0.0464655 | 0.0290542 | 3.5074 | 0.18996 |
| oscillatory | 9 → 17 | Fixed CPPN + CMA-ES | 0.0406642 | 0.0405496–0.0408386 | 0.0403918 | 83.3017 | 0.18317 |
| oscillatory | 9 → 17 | CPPN-NEAT | 0.0409704 | 0.0406257–0.042236 | 0.0405898 | 75.3972 | 0.18412 |
| oscillatory | 9 → 33 | Direct + CMA-ES | 0.0301203 | 0.0199666–0.0418088 | 0.0290941 | 11.2113 | 0.60883 |
| oscillatory | 9 → 33 | Fixed CPPN + CMA-ES | 0.0404992 | 0.0403858–0.0407074 | 0.0404297 | 373.157 | 0.75025 |
| oscillatory | 9 → 33 | CPPN-NEAT | 0.0406999 | 0.0404223–0.0420516 | 0.0405997 | 346.323 | 0.58818 |

New-pair error excludes a pair only when both endpoints were training coordinates. All methods use the same dense linear inference function after decoding. Timings are descriptive measurements on this execution environment, not portable speed guarantees.

## Oracle interpolation diagnostic

This interpolates exact training targets. It is not an evolved competitor or a guaranteed lower bound on every method's transfer error.

| Target | Train → test nodes/layer | MSE | New-pair MSE |
| --- | --- | ---: | ---: |
| regular | 5 → 9 | 0.0041664 | 0.00602639 |
| regular | 5 → 17 | 0.00533536 | 0.0058406 |
| regular | 5 → 33 | 0.00578667 | 0.00592264 |
| regular | 9 → 17 | 0.000393727 | 0.000547053 |
| regular | 9 → 33 | 0.000499369 | 0.000539497 |
| oscillatory | 5 → 9 | 0.0426297 | 0.0616608 |
| oscillatory | 5 → 17 | 0.0442563 | 0.0484473 |
| oscillatory | 5 → 33 | 0.0448357 | 0.0458892 |
| oscillatory | 9 → 17 | 0.00573397 | 0.00796691 |
| oscillatory | 9 → 33 | 0.0065417 | 0.00706737 |

## Verification and interpretation

- Every saved winner was independently replayed in Python: 60 models, 210 model/grid outcomes and 14 oracle outcomes. Maximum checked numeric discrepancy: **3.11e-15**.
- Training used **245,760 fitness calls** and **8,683,520 CPPN queries**. Final loss/timing diagnostics used **3,060,720 further CPPN queries**, without optimizer updates.
- The audit checks budgets, monotone curves, graph/vector consistency, metrics, nested-grid preservation and work accounting. It locates each reported first threshold hit within the correct batch; individual candidate losses were not exported, so its exact within-batch position is not independently replayed.
- Equal CMA-ES settings control the optimizer family, population and initial sigma. Different dimensions still change adaptation constants, parameterization and initial phenotype distributions. CPPN-NEAT compares a complete alternative pipeline.
- Equal seed labels do not imply equal random perturbations, and equal evaluation counts do not imply equal compute.
- Both target rules stay within [0, 0.8], but their variances differ. Compare encodings within each target; do not infer cross-target difficulty from raw MSE.
- Five seeds support descriptive comparisons. These results do not establish general algorithm superiority or reproduce a published research benchmark.
