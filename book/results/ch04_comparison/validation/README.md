# Chapter 4 comparison validation

Executed **2026-12-04**, Linux x86_64, Rust **1.100.0**. The
[provenance record](provenance.json) includes CPU/OS, compiler details, base
commit, lockfile/source/binary hashes and release configuration. Source hashes
were recorded before the full study. No local build or other study ran
concurrently with its timing measurements. The environment is shared; timings
are descriptive, not isolated or portable performance guarantees.

## Checks performed

| Check | Observed result |
| --- | --- |
| rustfmt / strict Clippy | Passed for all targets/features. |
| Default tests | **291 passed**, including six new example tests. |
| All-feature debug and release tests | **297 passed** in each mode, including doctests and example tests. |
| Rust 1.85.1 compatibility | All **six new example tests** passed; unchanged dependency versions. |
| Criterion smoke checks | All **17 existing cases** passed. No new Criterion timing study is claimed. |
| Documentation | Passed with `RUSTDOCFLAGS=-D warnings`. |
| Complete study | **60/60 runs**, **245,760 evaluations**; all declared seeds retained. |
| Independent numerical replay | **60 winners / 210 model-grid outcomes / 14 oracle outcomes** passed; maximum discrepancy **3.11e-15**. |
| Deterministic smoke replay | All model, curve, outcome and work-count values matched; timing fields excluded. |
| Output protection | Nonempty Rust/report outputs rejected; a rejected Rust rerun changed no files. |
| Audit rejection | A modified transfer MSE was rejected, including under Python `-O`. |
| Historical preservation | All **520 pre-existing tracked result/notebook files** unchanged from the base commit. |

The six new deterministic tests check fixed-CPPN parameter ordering/functions,
public HyperNEAT matrix extraction, exact bilinear interpolation, preservation
of nested-grid values and bounds, new-coordinate error denominators, and the
equivalence of matrix MSE to linear-controller basis probes. Cargo's explicit
`test = true` example target includes them in normal workspace tests.

The Python report implements its own DAG evaluation, target formulas and
interpolation. It verifies saved winners and metrics, not the entire evolutionary
trajectory. Exact within-batch first-hit positions and elapsed timings are not
independently replayed. It cannot establish the historical absence of tuning.
No settings were changed after smoke/full outcomes in this execution.

## Commands

```sh
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
cargo test --workspace --locked
cargo test --workspace --all-features --locked
cargo test --workspace --all-features --release --locked
cargo +1.85.1 test -p nevo --example ch04_compare --locked
cargo bench -p nevo --bench foundations --bench indirect --locked -- --test
RUSTDOCFLAGS="-D warnings" cargo doc --workspace --all-features --no-deps --locked
cargo run -p nevo --example ch04_compare --release --locked -- results/ch04_comparison_smoke --smoke
cargo run -p nevo --example ch04_compare --release --locked -- results/ch04_comparison
python scripts/report_ch04_comparison.py --input results/ch04_comparison --output results/ch04_comparison_report
```

The `RUSTDOCFLAGS` assignment above uses POSIX shell syntax; PowerShell can set
`$env:RUSTDOCFLAGS = "-D warnings"` before running `cargo doc`.

Command logs are retained in this directory. Absolute workspace paths are
replaced with `<workspace>` / `<repo>` and trailing blank log lines removed;
raw study CSVs are copied unchanged.
[preservation.json](preservation.json) records historical-file checks, and
[replay.json](replay.json) records the second smoke run and overwrite rejection.
GitHub Actions also runs the comparison smoke mode and Python replay on Linux
and Windows. Remote CI status belongs to the PR checks.
