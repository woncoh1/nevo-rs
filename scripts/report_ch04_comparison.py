#!/usr/bin/env python3
"""Replay and summarize the Chapter 4 direct/indirect comparison.

Uses only Python's standard library. The Rust example performs the searches;
this script independently reconstructs saved winners and validates their
reported losses. It never changes raw inputs and refuses nonempty output
directories. Passing checks is numerical replay, not external research
validation or proof that a protocol was fixed before execution.
"""

from collections import Counter, defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import heapq
import json
import math
import statistics


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("direct_cma", "cppn_cma", "cppn_neat")
TARGETS = ("regular", "oscillatory")
LABELS = {
    "direct_cma": "Direct + CMA-ES",
    "cppn_cma": "Fixed CPPN + CMA-ES",
    "cppn_neat": "CPPN-NEAT",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


class Checks:
    """Count checked invariants and retain the maximum numerical discrepancy."""

    def __init__(self):
        self.counts = Counter()
        self.errors = defaultdict(float)

    def check(self, condition, label):
        require(condition, label)
        self.counts[label] += 1

    def near(self, actual, expected, label):
        error = abs(actual - expected)
        self.check(math.isfinite(actual) and math.isfinite(expected)
                   and math.isclose(actual, expected, abs_tol=2e-12, rel_tol=2e-10), label)
        self.errors[label] = max(self.errors[label], error)


def read_csv(directory, name):
    with (directory / name).open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(all(None not in row and all(v is not None for v in row.values()) for row in rows),
            f"Malformed rows: {name}")
    return rows


def grouped(rows, key="run_id"):
    result = defaultdict(list)
    for row in rows:
        result[row[key]].append(row)
    return result


def coordinate(index, size):
    return -1.0 + 2.0 * index / (size - 1)


def target_weights(target, size):
    result = []
    for source in range(size):
        s = coordinate(source, size)
        for output in range(size):
            t = coordinate(output, size)
            if target == "regular":
                result.append(0.8 * math.exp(-3.0 * (s - t) ** 2))
            elif target == "oscillatory":
                result.append(0.4 + 0.4 * math.sin(7.0 * s + 3.0 * t)
                              * math.cos(5.0 * t - 2.0 * s))
            else:
                raise ValueError(f"Unknown target: {target}")
    return result


def mean(values):
    return sum(values) / len(values)


def variance(values):
    center = mean(values)
    return mean([(value - center) ** 2 for value in values])


def mse(expected, actual):
    require(len(expected) == len(actual) and len(expected) > 0, "MSE dimensions")
    return mean([(a - b) ** 2 for a, b in zip(expected, actual)])


def novel_indices(train_size, size):
    require(size >= train_size and (size - 1) % (train_size - 1) == 0,
            "Transfer grids must contain the training coordinates")
    stride = (size - 1) // (train_size - 1)
    return [s * size + t for s in range(size) for t in range(size)
            if s % stride != 0 or t % stride != 0]


def interpolate(weights, old_size, size):
    """Bilinearly interpolate decoded weights, without consulting the target."""
    require(len(weights) == old_size * old_size, "Interpolation dimensions")
    result = []
    for source in range(size):
        x = source * (old_size - 1) / (size - 1)
        sx = min(math.floor(x), old_size - 2)
        dx = x - sx
        for output in range(size):
            y = output * (old_size - 1) / (size - 1)
            sy = min(math.floor(y), old_size - 2)
            dy = y - sy
            low = (1.0 - dy) * weights[sx * old_size + sy] + dy * weights[sx * old_size + sy + 1]
            high = ((1.0 - dy) * weights[(sx + 1) * old_size + sy]
                    + dy * weights[(sx + 1) * old_size + sy + 1])
            result.append((1.0 - dx) * low + dx * high)
    return result


def activate(name, value):
    if name == "Sigmoid":
        if value >= 0.0:
            return 1.0 / (1.0 + math.exp(-4.9 * value))
        exponential = math.exp(4.9 * value)
        return exponential / (1.0 + exponential)
    functions = {"Tanh": math.tanh, "Gaussian": lambda x: math.exp(-x * x),
                 "Sine": math.sin, "Linear": lambda x: x, "Absolute": abs,
                 "Square": lambda x: x * x}
    return functions[name](value)


class Cppn:
    """Independent, innovation-ordered scalar DAG evaluator."""

    def __init__(self, node_rows, connections, checks):
        self.nodes = {int(row["id"]): row for row in node_rows}
        checks.check(list(self.nodes) == sorted(self.nodes) and len(self.nodes) == len(node_rows),
                     "unique_sorted_node_ids")
        self.inputs = [i for i, n in self.nodes.items() if n["kind"] == "Input"]
        self.outputs = [i for i, n in self.nodes.items() if n["kind"] == "Output"]
        biases = [i for i, n in self.nodes.items() if n["kind"] == "Bias"]
        checks.check(len(self.inputs) == 4 and len(self.outputs) == 1 and len(biases) == 1,
                     "cppn_roles")
        self.bias = biases[0]
        allowed = {"Sigmoid", "Tanh", "Gaussian", "Sine", "Linear", "Absolute", "Square"}
        for node in self.nodes.values():
            checks.check(node["kind"] in {"Input", "Bias", "Hidden", "Output"}, "valid_node_kind")
            checks.check(node["activation"] in allowed if node["kind"] in {"Hidden", "Output"}
                         else node["activation"] == "", "valid_node_activation")
        checks.check(self.nodes[self.outputs[0]]["activation"] == "Tanh", "bounded_cppn_output")
        innovations = [int(edge["innovation"]) for edge in connections]
        checks.check(innovations == sorted(set(innovations)), "unique_sorted_innovations")
        endpoints = [(int(edge["from"]), int(edge["to"])) for edge in connections]
        checks.check(len(set(endpoints)) == len(endpoints), "unique_endpoints")
        self.incoming = defaultdict(list)
        outgoing = defaultdict(list)
        indegrees = {i: 0 for i in self.nodes}
        self.enabled = 0
        for edge in connections:
            source, output = int(edge["from"]), int(edge["to"])
            weight = float(edge["weight"])
            checks.check(source in self.nodes and output in self.nodes, "endpoints_exist")
            checks.check(self.nodes[output]["kind"] not in {"Input", "Bias"}
                         and self.nodes[source]["kind"] != "Output" and source != output,
                         "feedforward_endpoints")
            checks.check(math.isfinite(weight), "finite_weights")
            checks.check(edge["enabled"] in {"true", "false"}, "valid_enabled_flag")
            if edge["enabled"] == "true":
                self.enabled += 1
                self.incoming[output].append((source, weight))
                outgoing[source].append(output)
                indegrees[output] += 1
        ready = [i for i in self.nodes if indegrees[i] == 0]
        heapq.heapify(ready)
        self.order = []
        while ready:
            node = heapq.heappop(ready)
            self.order.append(node)
            for target in outgoing[node]:
                indegrees[target] -= 1
                if indegrees[target] == 0:
                    heapq.heappush(ready, target)
        checks.check(len(self.order) == len(self.nodes), "acyclic_enabled_graph")

    def forward(self, inputs):
        values = dict(zip(self.inputs, inputs))
        values[self.bias] = 1.0
        for node in self.order:
            if self.nodes[node]["kind"] in {"Hidden", "Output"}:
                total = 0.0
                for source, weight in self.incoming[node]:
                    total += values[source] * weight
                values[node] = activate(self.nodes[node]["activation"], total)
        return values[self.outputs[0]]

    def weights(self, size):
        return [self.forward([coordinate(s, size), -1.0, coordinate(t, size), 1.0])
                for s in range(size) for t in range(size)]


def check_metrics(row, expected, actual, train_size, size, checks):
    loss = mse(expected, actual)
    target_variance = variance(expected)
    checks.near(float(row["mse"]), loss, "replayed_mse")
    checks.near(float(row["target_variance"]), target_variance, "replayed_target_variance")
    checks.near(float(row["nmse"]), loss / target_variance, "replayed_nmse")
    indices = novel_indices(train_size, size)
    checks.check(int(row["new_pairs"]) == len(indices) == size * size - train_size * train_size,
                 "new_pair_count")
    if indices:
        new_loss = mse([expected[i] for i in indices], [actual[i] for i in indices])
        checks.near(float(row["new_mse"]), new_loss, "replayed_new_pair_mse")
    else:
        checks.check(row["new_mse"] == "", "no_novel_metric_on_training_grid")
    checks.check(all(math.isfinite(x) and -1.0 <= x <= 1.0 for x in actual),
                 "finite_bounded_phenotype")


def load_study(directory):
    checks = Checks()
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    checks.check(manifest["protocol"] == "ch04-comparison-v1", "known_protocol")
    checks.check(type(manifest["smoke"]) is bool, "smoke_flag")
    smoke = manifest["smoke"]
    expected_config = {
        "seeds": [0] if smoke else list(range(5)),
        "train_sizes": [5, 9], "test_sizes": [5, 9, 17, 33],
        "targets": list(TARGETS), "methods": list(METHODS),
        "population": 8 if smoke else 64, "batches": 3 if smoke else 64,
        "threshold_nmse": 0.01, "timing_repeats": 3 if smoke else 5,
        "decode_iterations": 1 if smoke else 10,
        "inference_iterations": 5 if smoke else 100,
    }
    for key, expected in expected_config.items():
        checks.check(manifest[key] == expected, f"declared_{key}")
    names = ("runs.csv", "curves.csv", "parameters.csv", "nodes.csv", "connections.csv",
             "transfer.csv", "oracle.csv")
    tables = {name: read_csv(directory, name) for name in names}
    runs = {row["run_id"]: row for row in tables["runs.csv"]}
    expected_runs = {
        f"{target}_{method}_n{size}_seed{seed}": (target, method, size, seed)
        for target in TARGETS for method in METHODS
        for size in manifest["train_sizes"] for seed in manifest["seeds"]
    }
    checks.check(len(runs) == len(tables["runs.csv"]) and set(runs) == set(expected_runs),
                 "complete_unique_runs")
    by_run = {name: grouped(tables[name]) for name in names if name not in {"runs.csv", "oracle.csv"}}
    for name, groups in by_run.items():
        methods = {"direct_cma", "cppn_cma"} if name == "parameters.csv" else (
            {"cppn_cma", "cppn_neat"} if name in {"nodes.csv", "connections.csv"} else set(METHODS))
        checks.check(set(groups) == {key for key, value in expected_runs.items() if value[1] in methods},
                     f"complete_run_groups_{name}")

    population, batches = manifest["population"], manifest["batches"]
    budget = population * batches
    decode_count = 2 + manifest["timing_repeats"] * manifest["decode_iterations"]
    inference_count = 1 + manifest["timing_repeats"] * manifest["inference_iterations"]
    for run_id, run in runs.items():
        target, method, train_size, seed = expected_runs[run_id]
        checks.check((run["target"], run["method"], int(run["train_size"]), int(run["seed"]))
                     == (target, method, train_size, seed), "run_identity")
        checks.check((int(run["population"]), int(run["batches"]), int(run["evaluations"]))
                     == (population, batches, budget), "fixed_evaluation_budget")
        checks.check(int(run["phenotype_weights"]) == train_size * train_size, "training_phenotype_size")
        checks.check(int(run["training_weight_values"]) == budget * train_size * train_size,
                     "training_weight_count")
        checks.check(int(run["training_cppn_queries"])
                     == (0 if method == "direct_cma" else budget * train_size * train_size),
                     "training_query_count")
        for field in ("training_seconds", "evaluation_seconds", "optimizer_seconds"):
            checks.check(math.isfinite(float(run[field])) and float(run[field]) >= 0, "finite_training_timing")
        checks.near(float(run["training_seconds"]), float(run["evaluation_seconds"])
                    + float(run["optimizer_seconds"]), "training_timing_sum")

        expected = target_weights(target, train_size)
        target_variance = variance(expected)
        checks.near(float(run["target_mean"]), mean(expected), "training_target_mean")
        checks.near(float(run["target_variance"]), target_variance, "training_target_variance")
        curves = by_run["curves.csv"][run_id]
        checks.check([int(row["batch"]) for row in curves] == list(range(1, batches + 1)),
                     "complete_batch_sequence")
        checks.check([int(row["evaluations"]) for row in curves]
                     == [population * batch for batch in range(1, batches + 1)], "curve_budgets")
        losses = [float(row["train_mse"]) for row in curves]
        checks.check(all(math.isfinite(loss) and loss >= 0 for loss in losses), "finite_curve_losses")
        checks.check(all(left >= right for left, right in zip(losses, losses[1:])), "monotone_training_curves")
        for row in curves:
            checks.near(float(row["train_nmse"]), float(row["train_mse"]) / target_variance,
                        "curve_nmse")
        checks.near(float(run["initial_mse"]), losses[0], "initial_mse_first_batch")
        checks.near(float(run["train_mse"]), losses[-1], "final_mse_last_batch")
        selected_job, selected_batch = int(run["selected_job_id"]), int(run["selected_batch"])
        checks.check(0 <= selected_job < budget and selected_batch == selected_job // population + 1,
                     "selected_job_and_batch")
        checks.near(losses[selected_batch - 1], losses[-1], "selected_batch_has_final_winner")
        first_hit = next((i + 1 for i, row in enumerate(curves)
                          if float(row["train_nmse"]) <= manifest["threshold_nmse"]), None)
        if first_hit is None:
            checks.check(run["first_hit_evaluation"] == "", "threshold_not_reached")
        else:
            hit = int(run["first_hit_evaluation"])
            checks.check((first_hit - 1) * population < hit <= first_hit * population,
                         "threshold_evaluation_in_first_hit_batch")

        parameters = by_run["parameters.csv"].get(run_id, [])
        values = [float(row["value"]) for row in parameters]
        if method != "cppn_neat":
            dimensions = train_size * train_size if method == "direct_cma" else 25
            checks.check([int(row["index"]) for row in parameters] == list(range(dimensions)),
                         "complete_parameter_vector")
            checks.check(all(math.isfinite(value) for value in values), "finite_parameters")
        if method == "direct_cma":
            checks.check(int(run["genotype_parameters"]) == train_size * train_size,
                         "direct_parameter_count")
            checks.check(all(int(run[key]) == 0 for key in
                             ("genotype_nodes", "genotype_connections", "enabled_connections")),
                         "direct_has_no_graph_metadata")
            decoded_train = [math.tanh(value) for value in values]
            decode = lambda size: interpolate(decoded_train, train_size, size)
        else:
            nodes = by_run["nodes.csv"][run_id]
            connections = by_run["connections.csv"][run_id]
            cppn = Cppn(nodes, connections, checks)
            checks.check(int(run["genotype_nodes"]) == len(nodes), "graph_node_count")
            checks.check(int(run["genotype_connections"]) == int(run["genotype_parameters"])
                         == len(connections), "all_graph_genes_counted")
            checks.check(int(run["enabled_connections"]) == cppn.enabled, "enabled_graph_count")
            if method == "cppn_cma":
                expected_nodes = [(i, "Input", "") for i in range(4)] + [
                    (4, "Bias", ""), (5, "Output", "Tanh"), (6, "Hidden", "Gaussian"),
                    (7, "Hidden", "Sine"), (8, "Hidden", "Linear"), (9, "Hidden", "Absolute")]
                checks.check([(int(n["id"]), n["kind"], n["activation"]) for n in nodes]
                             == expected_nodes, "fixed_cppn_node_architecture")
                endpoints = [(i, h) for h in range(6, 10) for i in range(5)]
                endpoints += [(h, 5) for h in range(6, 10)] + [(4, 5)]
                checks.check([(int(c["from"]), int(c["to"])) for c in connections] == endpoints
                             and cppn.enabled == 25, "fixed_cppn_connection_architecture")
                for value, connection in zip(values, connections):
                    checks.near(value, float(connection["weight"]), "fixed_cppn_parameters_match_graph")
            decode = cppn.weights
            decoded_train = decode(train_size)
        checks.near(float(run["train_mse"]), mse(expected, decoded_train), "replayed_training_mse")
        checks.near(float(run["train_nmse"]), mse(expected, decoded_train) / target_variance,
                    "replayed_training_nmse")

        transfer = by_run["transfer.csv"][run_id]
        sizes = [size for size in manifest["test_sizes"] if size >= train_size]
        checks.check([int(row["test_size"]) for row in transfer] == sizes, "complete_transfer_grids")
        for row, size in zip(transfer, sizes):
            actual = decode(size)
            check_metrics(row, target_weights(target, size), actual, train_size, size, checks)
            checks.check(int(row["phenotype_weights"]) == size * size, "transfer_phenotype_size")
            checks.check(int(row["diagnostic_cppn_queries"])
                         == (0 if method == "direct_cma" else decode_count * size * size),
                         "diagnostic_query_count")
            checks.check(int(row["diagnostic_inference_calls"]) == inference_count, "diagnostic_inference_count")
            for key in ("decode_seconds", "inference_seconds"):
                checks.check(math.isfinite(float(row[key])) and float(row[key]) >= 0, "finite_diagnostic_timing")
            stride = (size - 1) // (train_size - 1)
            for s in range(train_size):
                for t in range(train_size):
                    checks.near(actual[s * stride * size + t * stride], decoded_train[s * train_size + t],
                                "transfer_preserves_training_weights")

    oracles = tables["oracle.csv"]
    expected_oracles = {(target, train, size) for target in TARGETS
                        for train in manifest["train_sizes"] for size in manifest["test_sizes"] if size >= train}
    oracle_keys = [(row["target"], int(row["train_size"]), int(row["test_size"])) for row in oracles]
    checks.check(len(oracles) == len(expected_oracles) and set(oracle_keys) == expected_oracles,
                 "complete_unique_oracle_grids")
    for row, (target, train_size, size) in zip(oracles, oracle_keys):
        actual = interpolate(target_weights(target, train_size), train_size, size)
        check_metrics(row, target_weights(target, size), actual, train_size, size, checks)
    return manifest, tables, checks


def metric(rows, field, scale=1.0):
    return statistics.median(float(row[field]) * scale for row in rows)


def numeric(value):
    return f"{value:.6g}"


def summary(manifest, tables, checks):
    runs, transfers = tables["runs.csv"], tables["transfer.csv"]
    by_id = {row["run_id"]: row for row in runs}
    seeds = len(manifest["seeds"])
    budget = manifest["population"] * manifest["batches"]
    lines = ["# Chapter 4: direct versus indirect encoding", "",
             "**Smoke check only; do not use these outcomes as performance evidence.**" if manifest["smoke"] else
             f"Executed: **{len(runs)} runs**, **{seeds} seeds** per condition, **{budget:,} evaluations** per run.",
             "", "All tables use medians across the declared seeds unless stated otherwise. "
             "Lower error is better. This experiment fits a linear weight matrix; it is not a control-task benchmark.",
             "", "## Training accuracy and cost", "",
             "| Target | Nodes/layer | Method | MSE | NMSE | Threshold hits | Hit evals | GES seconds | Scalar genes | Nodes / links |",
             "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for target in TARGETS:
        for size in manifest["train_sizes"]:
            for method in METHODS:
                rows = [r for r in runs if r["target"] == target and r["method"] == method and int(r["train_size"]) == size]
                hits = sum(bool(row["first_hit_evaluation"]) for row in rows)
                hit_evaluations = [int(row["first_hit_evaluation"]) for row in rows if row["first_hit_evaluation"]]
                hit_median = numeric(statistics.median(hit_evaluations)) if hit_evaluations else "—"
                nodes = numeric(metric(rows, "genotype_nodes"))
                links = numeric(metric(rows, "genotype_connections"))
                lines.append(f"| {target} | {size} | {LABELS[method]} | {numeric(metric(rows, 'train_mse'))} "
                             f"| {numeric(metric(rows, 'train_nmse'))} | {hits}/{seeds} "
                             f"| {hit_median} | {numeric(metric(rows, 'training_seconds'))} | {numeric(metric(rows, 'genotype_parameters'))} "
                             f"| {nodes} / {links} |")
    lines += ["", "NMSE is MSE divided by target variance on that grid. The threshold is training NMSE ≤ "
              f"{manifest['threshold_nmse']}; all runs continue to the full budget. Hit evals is the median first-hit "
              "evaluation among hits only; a dash means no hits. Scalar genes include disabled "
              "NEAT connection genes; nodes and links report graph metadata separately. These counts are not heap-byte estimates.",
              "", "## Transfer without further training", "",
              "Direct winners use bilinear interpolation of their learned, tanh-decoded weights. CPPNs are sampled "
              "at the new coordinates. Rows at the training resolution are replay checks, not transfer claims. "
              "The 5-, 9-, 17- and 33-node layers require 25, 81, 289 and 1,089 dense phenotype weights. "
              "Each transferred winner retains its original genotype; interpolation is also an indirect expansion rule.", "",
              "| Target | Train → test nodes/layer | Method | MSE | MSE range | New-pair MSE | Decode µs | Inference µs |",
              "| --- | --- | --- | ---: | --- | ---: | ---: | ---: |"]
    for target in TARGETS:
        for train_size in manifest["train_sizes"]:
            for size in manifest["test_sizes"]:
                if size <= train_size:
                    continue
                for method in METHODS:
                    rows = [row for row in transfers if int(row["test_size"]) == size
                            and by_id[row["run_id"]]["target"] == target
                            and by_id[row["run_id"]]["method"] == method
                            and int(by_id[row["run_id"]]["train_size"]) == train_size]
                    losses = [float(row["mse"]) for row in rows]
                    lines.append(f"| {target} | {train_size} → {size} | {LABELS[method]} "
                                 f"| {numeric(metric(rows, 'mse'))} | {numeric(min(losses))}–{numeric(max(losses))} "
                                 f"| {numeric(metric(rows, 'new_mse'))} | {numeric(metric(rows, 'decode_seconds', 1e6))} "
                                 f"| {numeric(metric(rows, 'inference_seconds', 1e6))} |")
    lines += ["", "New-pair error excludes a pair only when both endpoints were training coordinates. "
              "All methods use the same dense linear inference function after decoding. Timings are descriptive "
              "measurements on this execution environment, not portable speed guarantees.",
              "", "## Oracle interpolation diagnostic", "",
              "This interpolates exact training targets. It is not an evolved competitor or a guaranteed lower "
              "bound on every method's transfer error.", "",
              "| Target | Train → test nodes/layer | MSE | New-pair MSE |", "| --- | --- | ---: | ---: |"]
    for row in tables["oracle.csv"]:
        if row["train_size"] != row["test_size"]:
            lines.append(f"| {row['target']} | {row['train_size']} → {row['test_size']} "
                         f"| {numeric(float(row['mse']))} | {numeric(float(row['new_mse']))} |")
    total_queries = sum(int(row["training_cppn_queries"]) for row in runs)
    diagnostic_queries = sum(int(row["diagnostic_cppn_queries"]) for row in transfers)
    maximum = max(checks.errors.values(), default=0)
    lines += ["", "## Verification and interpretation", "",
              f"- Every saved winner was independently replayed in Python: {len(runs)} models, "
              f"{len(transfers)} model/grid outcomes and {len(tables['oracle.csv'])} oracle outcomes. "
              f"Maximum checked numeric discrepancy: **{maximum:.3g}**.",
              f"- Training used **{len(runs) * budget:,} fitness calls** and **{total_queries:,} CPPN queries**. "
              f"Final loss/timing diagnostics used **{diagnostic_queries:,} further CPPN queries**, without optimizer updates.",
              "- The audit checks budgets, monotone curves, graph/vector consistency, metrics, nested-grid preservation "
              "and work accounting. It locates each reported first threshold hit within the correct batch; individual "
              "candidate losses were not exported, so its exact within-batch position is not independently replayed.",
              "- Equal CMA-ES settings control the optimizer family, population and initial sigma. Different dimensions "
              "still change adaptation constants, parameterization and initial phenotype distributions. "
              "CPPN-NEAT compares a complete alternative pipeline.",
              "- Equal seed labels do not imply equal random perturbations, and equal evaluation counts do not imply equal compute.",
              "- Both target rules stay within [0, 0.8], but their variances differ. Compare encodings within each target; "
              "do not infer cross-target difficulty from raw MSE.",
              "- Five seeds support descriptive comparisons. These results do not establish general algorithm superiority "
              "or reproduce a published research benchmark.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "results/ch04_comparison")
    parser.add_argument("--output", type=Path, default=ROOT / "results/ch04_comparison_report")
    args = parser.parse_args()
    source, output = args.input.resolve(), args.output.resolve()
    require(source.is_dir(), f"Input directory does not exist: {source}")
    require(output != source and source not in output.parents, "Output must be outside the raw input directory")
    require(not output.exists() or output.is_dir() and not any(output.iterdir()),
            "Output directory is nonempty; choose a new directory")
    raw_files = sorted(source.glob("*.csv")) + sorted(source.glob("manifest.*"))
    hashes = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in raw_files}
    manifest, tables, checks = load_study(source)
    report = summary(manifest, tables, checks)
    require(hashes == {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in raw_files},
            "Raw inputs changed during audit")
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.md").write_text(report, encoding="utf-8")
    audit = {"protocol": manifest["protocol"], "smoke": manifest["smoke"],
             "models_replayed": len(tables["runs.csv"]), "model_grid_outcomes": len(tables["transfer.csv"]),
             "oracle_outcomes": len(tables["oracle.csv"]), "checks": dict(sorted(checks.counts.items())),
             "maximum_absolute_discrepancies": dict(sorted(checks.errors.items())), "raw_sha256": hashes,
             "limitations": ["Independent numerical replay, not external reference validation.",
                             "Exact within-batch first-hit candidate and timings are not independently reproduced.",
                             "Execution cannot establish historical absence of tuning."]}
    (output / "audit.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"Replayed {audit['models_replayed']} winners and {audit['model_grid_outcomes']} grid outcomes; "
          f"report: {output / 'report.md'}")


if __name__ == "__main__":
    main()
