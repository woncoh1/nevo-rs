# Chapter 4 · Direct versus indirect comparison

Recorded **2026-12-04** with Rust **1.100.0**, Linux x86_64, on an Intel Xeon
Platinum 8573C. **All 60 runs completed**, using 4,096 fitness evaluations each
and five seeds per condition. The [protocol](../../ch04_comparison.md) and exact
[manifest](manifest.md) were written before evolution; settings were unchanged
after the smoke check. The [November 30 results](../ch04/README.md) remain intact.

**No method dominates this study.** It measures fitting and resampling a linear
weight matrix, not performance in an agent-control task.

## Main findings

For the original regular target, train at five nodes per layer and transfer to
nine without further optimization:

| Method | Median training MSE | Median 5→9 MSE | Transfer MSE range |
| --- | ---: | ---: | ---: |
| Direct + CMA-ES, bilinear transfer | 0.001528 | **0.004440** | 0.004162–0.004983 |
| Fixed CPPN + CMA-ES | 0.015731 | 0.013659 | 0.001734–0.022073 |
| CPPN-NEAT | 0.038706 | 0.035494 | 0.004956–0.088486 |

Direct interpolation is a strong baseline here. The five CPPN-NEAT transfer
losses reproduce the earlier experiment exactly; its training losses differ by
at most approximately `1e-16` because this runner records raw MSE instead of
recovering it from transformed fitness.

When trained separately at **nine nodes**, the fixed CPPN achieves lower median
regular-target training MSE than direct encoding: **0.017980 versus 0.035701**,
winning four of five paired seeds. It stores **25 rather than 81 scalar genes**,
but takes more measured training time: **0.134 versus 0.101 seconds**. This is
an advantage under the declared evaluation budget, not a runtime advantage.

The oscillatory target remains poorly fitted. Most indirect median training
NMSE values are near **1**, the error of the best constant predictor. Lower
error than direct encoding therefore does not establish successful pattern
learning. At nine training nodes, direct interpolation has lower median
oscillatory transfer error at 17 and 33 nodes than either CPPN. Only **one of
60 runs** reaches the prespecified training threshold, **NMSE ≤ 0.01**.

The complete [generated report](report.md) contains all condition medians,
transfer ranges, new-coordinate errors, genotype counts, training/decoding/
inference timings and oracle interpolation diagnostics. All per-seed outcomes
remain in the CSVs.

## Interpretation limits

- The two CMA methods share population, initial mean, sigma and optimizer
  implementation. Representations, initial phenotype distributions and, at
  nine nodes, dimensions still differ. CPPN-NEAT is a separate complete pipeline.
- Direct bilinear transfer also keeps its original genotype unchanged. Constant
  genotype size during transfer alone is not a CPPN advantage. Scalar counts
  exclude topology storage; NEAT node and connection metadata are separate.
- Training scaling was measured at **5 and 9** nodes. Measurements at **17 and
  33** concern transfer, decoding and inference. Every method uses the same dense
  inference function; its small timing differences are measurement noise.
- Five seeds and two fixed targets support descriptive comparisons. They do
  not establish general algorithm superiority. Larger training budgets, more
  seeds and control tasks are **proposed extensions, not executed measurements**.

## Data and verification

| File | Contents |
| --- | --- |
| [runs.csv](runs.csv) | All 60 outcomes, budgets, first threshold hits, model sizes and training costs. |
| [curves.csv](curves.csv) | All 3,840 best-so-far training measurements. |
| [transfer.csv](transfer.csv) | 210 winner/resolution evaluations, new-pair loss and timing/work counts. |
| [oracle.csv](oracle.csv) | 14 exact-training-target interpolation diagnostics; not evolved competitors. |
| [parameters.csv](parameters.csv), [nodes.csv](nodes.csv), [connections.csv](connections.csv) | Complete winner vectors and CPPN graphs, including disabled genes and activation functions. |
| [audit.json](audit.json) | Independent Python replay checks and raw-file hashes. |
| [Validation](validation/README.md) | Commands, checks, source hashes and runtime provenance. |

Training used **245,760 fitness calls** and **8,683,520 CPPN queries**. Final
loss/timing diagnostics used **3,060,720 additional CPPN queries**, with no
optimizer updates. The independent replay reconstructed every winner and
recomputed all reported errors; maximum numeric discrepancy was **3.11e-15**.
This is numerical replay, not validation against an external implementation.

## Reproduce

From the repository root, use fresh output directories:

```sh
cargo run -p nevo --example ch04_compare --release --locked -- results/ch04_comparison
python scripts/report_ch04_comparison.py --input results/ch04_comparison --output results/ch04_comparison_report
```

To audit the committed data without rerunning searches:

```sh
python scripts/report_ch04_comparison.py --input book/results/ch04_comparison --output results/ch04_recorded_audit
```

Rust performs all evolution and measurements. The report requires only Python's
standard library. Timing depends on the machine and load; bitwise equivalence
across platforms is not promised.
