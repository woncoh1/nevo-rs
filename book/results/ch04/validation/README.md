# Chapter 4 validation · 2026-11-30

Checks ran on Linux x86_64 using the pinned **Rust 1.100.0** toolchain and
**Rust 1.85.1** for compatibility. `Cargo.lock` is unchanged. Logs use `<repo>`
and `<workspace>` in place of local absolute paths.

## Library and examples

| Check | Evidence |
| --- | --- |
| Default tests: 285 passed | [default-tests.log](default-tests.log) |
| All-feature tests: 291 passed | [all-features-tests.log](all-features-tests.log) |
| Release tests: 291 passed | [release-tests.log](release-tests.log) |
| Strict Clippy, all targets/features | [clippy.log](clippy.log) |
| Formatting and warning-free documentation | [gates.json](gates.json), [doc.log](doc.log) |
| Rust 1.85.1: 291 tests; both benchmark targets compile | [msrv-tests.log](msrv-tests.log), [msrv-bench.log](msrv-bench.log), [compiler](msrv-toolchain.log) |
| Ten foundations and seven indirect Criterion smoke cases | [foundations-smoke.log](foundations-smoke.log), [indirect-smoke.log](indirect-smoke.log) |
| Deterministic Chapter 4 walkthrough | [encoding-example.log](encoding-example.log) |
| All 20 full-budget experiment runs | [study.log](study.log) |

Repeat the main checks from the repository root:

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked
cargo test --workspace --all-features --release --locked
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
cargo bench -p nevo --bench foundations --locked -- --test
cargo bench -p nevo --bench indirect --locked -- --test
cargo +1.85.1 test --workspace --all-features --locked
cargo +1.85.1 bench -p nevo --benches --locked --no-run
```

Tests check known values and invariants rather than requiring every stochastic
run to converge. Benchmark smoke checks execute the cases; they establish no
timing baseline or speedup. The MSRV build used a separate target directory
with debug symbols and incremental compilation disabled to reduce disk use.

## Results and replay

[data_audit.json](data_audit.json) records an independent Python reconstruction
of all 15 winning CPPN graphs and five attention parameter vectors. The maximum
discrepancy against saved outputs/metrics is **3.33e-16**. It checks complete
grids, finite parameters, graph validity, neuron functions, selected batches,
budgets, monotone curves, model-size counts and diagnostic totals. The report
distinguishes numerical checks from manually reviewed protocol boundaries.

```sh
python scripts/audit_ch04.py --input book/results/ch04 --output results/ch04_audit.json
```

All **62 raw files** remained byte-for-byte unchanged during the audit.
[historical_files.json](historical_files.json) also records **428 tracked prior
result/notebook files** compared against the base commit, with no changes.
The existing 12-generation default-NEAT fingerprint regression still passes.

Independent reconstruction supplies an additional implementation check. It is
not comparison against a maintained external research library or a reproduction
of the original published environments. Read the [results report](../README.md)
for statistical and task-specific limits.

## Notebook and figures

The Chapter 4 notebook completed a fresh **Evcxr 0.22.0 / Rust 1.100.0** run:
**14 code cells**, counts 1–14, **zero error outputs**, and **two live SVG
figures**. The final replay assertions compare Rust predictions with the saved
CSV data. A first successful execution was followed by a second fresh run after
clarifying plot coordinates and colors; both completed. See
[notebook_checks.json](notebook_checks.json) and [notebook.log](notebook.log).

The notebook's temporary Cargo project resolves its dependencies separately
from the workspace lockfile. Its `nevo` dependency uses this checkout, and its
Plotters version is pinned. Notebook setup is in
[the notebook guide](../../../../notebooks/README.md).

The two notebook figures and all four report PNG/SVG pairs were visually
inspected. The report script only reads/plots CSVs; all recorded evolution,
phenotype evaluation and notebook computations are Rust. The separate audit is
explicitly an independent Python verification.

Local checks establish Linux behavior on the listed toolchains. GitHub Actions
also runs Linux/Windows and MSRV jobs; check the PR for remote results.
Cross-platform bitwise equality is not promised for transcendental functions
or eigendecomposition.
