#!/usr/bin/env python3
"""Validate and plot the saved Chapter 4 Rust experiments.

From the repository root:
    python scripts/plot_ch04.py --input results/ch04 --output results/ch04

Requires Python 3.10+, NumPy, and Matplotlib. This script reads recorded CSVs;
it runs no search, neural inference, or simulation. It requires the complete
four-experiment, five-seed study. Image and weight views always use seed 0,
chosen before inspecting outcomes. Raw experiment records remain unchanged.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import LogFormatterSciNotation, LogLocator, MaxNLocator, StrMethodFormatter


ROOT = Path(__file__).resolve().parents[1]
SEEDS = tuple(range(5))
EXPERIMENTS = ("cppn_regular", "cppn_less_regular", "hyperneat", "attention")
LABELS = ("CPPN: regular target", "CPPN: less regular target",
          "HyperNEAT: linear transform", "Attention: patch localization")
COLORS = ("#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00")
LINES = ("-", "--", "-.", ":", (0, (5, 1, 1, 1)))
INK, MUTED = "#243447", "#596675"
INTEGER_FIELDS = set("seed evaluations hidden_nodes connections batch side row column "
                     "size source sample selected_patch".split())
TEXT_FIELDS = {"experiment", "condition"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_csv(directory, name):
    with (directory / name).open(newline="", encoding="utf-8") as stream:
        records = list(csv.DictReader(stream))
    require(records, f"Empty input: {name}")
    result = []
    for row in records:
        require(None not in row and all(value is not None for value in row.values()),
                f"Incomplete CSV row in {name}")
        converted = {}
        for key, value in row.items():
            if key in TEXT_FIELDS:
                converted[key] = value
            elif value == "":
                converted[key] = None
            elif key in INTEGER_FIELDS or (key == "target" and name == "substrate_weights.csv"):
                converted[key] = int(value)
            else:
                converted[key] = float(value)
                require(math.isfinite(converted[key]), f"Nonfinite {key} in {name}")
        result.append(converted)
    return result


def groups(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def close(actual, expected, context):
    require(math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-12),
            f"Recorded MSE disagrees with {context}: {actual} != {expected}")


def matrix(rows, size, row_key, column_key, value_key):
    positions = {(row[row_key], row[column_key]) for row in rows}
    expected = {(r, c) for r in range(size) for c in range(size)}
    require(len(rows) == size * size and positions == expected,
            f"Missing or duplicate cells in {value_key} matrix")
    values = np.empty((size, size))
    for row in rows:
        values[row[row_key], row[column_key]] = row[value_key]
    require(np.isfinite(values).all(), f"Nonfinite {value_key} matrix")
    return values


def attention_metrics(rows):
    residuals = [(row[f"predicted_{axis}"] - row[f"target_{axis}"]) ** 2
                 for row in rows for axis in ("row", "col")]
    correct = sum(row["selected_patch"] == row["sample"] for row in rows)
    return float(np.mean(residuals)), 100 * correct / len(rows)


def load_study(directory):
    manifest = (directory / "manifest.md").read_text(encoding="utf-8")
    require("- Smoke only: false" in manifest, "Full-study figures require a non-smoke manifest")
    records = read_csv(directory, "runs.csv")
    expected = {(experiment, seed) for experiment in EXPERIMENTS for seed in SEEDS}
    runs = {(row["experiment"], row["seed"]): row for row in records}
    require(len(records) == 20 and set(runs) == expected,
            "Expected all four experiments and seeds 0..4, without duplicate runs")
    curves = groups(read_csv(directory, "curves.csv"), ("experiment", "seed"))
    require(set(curves) == expected, "Learning curves do not cover all runs")
    for key, rows in curves.items():
        rows.sort(key=lambda row: row["batch"])
        require([row["batch"] for row in rows] == list(range(1, 65)),
                f"Expected 64 complete batches for {key}")
        losses = [row["train_mse"] for row in rows]
        calls = [row["evaluations"] for row in rows]
        require(all(value >= 0 for value in losses), "MSE cannot be negative")
        require(all(right <= left + 1e-12 for left, right in zip(losses, losses[1:])),
                f"Best-so-far training loss increased for {key}")
        require(all(right > left for left, right in zip(calls, calls[1:])),
                f"Fitness call counts must increase for {key}")
        require(calls[-1] == runs[key]["evaluations"], f"Budget mismatch for {key}")
        close(losses[0], runs[key]["initial_mse"], f"initial curve {key}")
        close(losses[-1], runs[key]["train_mse"], f"final curve {key}")

    images = groups(read_csv(directory, "image_samples.csv"), ("experiment", "seed"))
    require(set(images) == {(experiment, seed) for experiment in EXPERIMENTS[:2] for seed in SEEDS},
            "Image samples do not cover both targets and all five seeds")
    for key, rows in images.items():
        require({row["side"] for row in rows} == {25}, "Expected 25x25 test images")
        target = matrix(rows, 25, "row", "column", "target")
        prediction = matrix(rows, 25, "row", "column", "prediction")
        require(np.abs(target).max() <= 1 and np.abs(prediction).max() <= 1,
                "Image values exceed the declared [-1,1] output range")
        close(float(np.mean((prediction - target) ** 2)), runs[key]["test_mse"], f"test image {key}")

    weights = groups(read_csv(directory, "substrate_weights.csv"), ("experiment", "seed", "size"))
    require(set(weights) == {("hyperneat", seed, size) for seed in SEEDS for size in (5, 9)},
            "Substrate samples must include both sizes for every seed")
    for (_, seed, size), rows in weights.items():
        target = matrix(rows, size, "target", "source", "expected")
        prediction = matrix(rows, size, "target", "source", "weight")
        require(np.abs(prediction).max() <= 1, "Decoded weights exceed the declared [-1,1] range")
        metric = "train_mse" if size == 5 else "test_mse"
        close(float(np.mean((prediction - target) ** 2)), runs[("hyperneat", seed)][metric],
              f"substrate seed {seed}, size {size}")

    attention = groups(read_csv(directory, "attention_samples.csv"), ("seed", "condition"))
    require(set(attention) == {(seed, condition) for seed in SEEDS
                              for condition in ("train", "changed_background")},
            "Attention samples must include both conditions for every seed")
    for (seed, condition), rows in attention.items():
        require(len(rows) == 16 and {row["sample"] for row in rows} == set(range(16)),
                "Attention requires each of the sixteen target locations exactly once")
        for row in rows:
            require(0 <= row["selected_patch"] < 16, "Selected patch index is out of range")
            # The driver places the target in patch sample, in row-major order.
            for axis, patch in (("row", row["sample"] // 4), ("col", row["sample"] % 4)):
                close(row[f"target_{axis}"], 2 * (2 * patch + 0.5) / 7 - 1,
                      "target patch center")
        metric = "train_mse" if condition == "train" else "test_mse"
        close(attention_metrics(rows)[0], runs[("attention", seed)][metric],
              f"attention seed {seed}, condition {condition}")
    return runs, curves, images, weights, attention


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": "#9CA5AF",
        "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlepad": 10,
        "axes.spines.top": False, "axes.spines.right": False,
        "xtick.color": MUTED, "ytick.color": MUTED,
        "grid.color": "#E0E5EB", "grid.linewidth": 0.7,
        "legend.frameon": False, "figure.facecolor": "white",
        "savefig.facecolor": "white", "svg.fonttype": "none",
        "svg.hashsalt": "nevo-ch04",
    })


def header(fig, title, subtitle):
    fig.text(0.065, 0.968, title, fontsize=18, weight="bold", va="top")
    fig.text(0.065, 0.922, subtitle, fontsize=10, color=MUTED, va="top")


def save(fig, directory, name):
    fig.savefig(directory / f"{name}.png", dpi=160)
    svg = directory / f"{name}.svg"
    fig.savefig(svg, metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text(encoding="utf-8").splitlines()) + "\n", encoding="utf-8")
    plt.close(fig)


def learning_figure(curves, output):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(left=0.09, right=0.97, bottom=0.15, top=0.81, hspace=0.43, wspace=0.28)
    header(fig, "Training progress across five seeds",
           "Best-so-far training MSE after Select · fixed budgets · all initial batches included")
    zeros = False
    for panel, (ax, experiment, label) in enumerate(zip(axes.flat, EXPERIMENTS, LABELS)):
        positive = [row["train_mse"] for seed in SEEDS for row in curves[(experiment, seed)]
                    if row["train_mse"] > 0]
        floor = min(positive) / 10 if positive else 1e-12
        for seed, color, line in zip(SEEDS, COLORS, LINES):
            rows = curves[(experiment, seed)]
            values = np.array([row["train_mse"] for row in rows])
            zeros |= bool(np.any(values == 0))
            ax.plot([row["evaluations"] for row in rows], np.maximum(values, floor),
                    color=color, linestyle=line, linewidth=1.6, label=f"Seed {seed}")
        ax.set_yscale("log")
        ax.set_title(f"({chr(97 + panel)}) {label}", loc="left")
        ax.set_xlabel("Fitness evaluations")
        ax.set_ylabel("Best training MSE")
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_xlim(0, max(row["evaluations"] for seed in SEEDS for row in curves[(experiment, seed)]))
        ax.grid(axis="y", which="major")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=5,
               loc="upper center", bbox_to_anchor=(0.51, 0.889))
    fig.text(0.065, 0.072,
             "One curve per independent seed. Each panel has its own logarithmic MSE range.", fontsize=10)
    note = "Final candidates were selected using training performance; transfer cases were evaluated afterward."
    if zeros:
        note += " Exact zeros use one tenth of the smallest positive MSE in their panel."
    fig.text(0.065, 0.037, note, fontsize=9, color=MUTED)
    save(fig, output, "learning_curves")


def heatmap(ax, values, title, cmap, low, high, extent=(-1, 1, -1, 1)):
    image = ax.imshow(values, origin="lower", extent=extent, interpolation="nearest",
                      cmap=cmap, vmin=low, vmax=high, aspect="equal")
    ax.set_title(title, loc="left")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.tick_params(length=2)
    for spine in ax.spines.values():
        spine.set_visible(False)
    return image


def image_figure(runs, images, output):
    fig = plt.figure(figsize=(12, 8.8))
    grid = fig.add_gridspec(2, 3, left=0.08, right=0.96, bottom=0.245,
                           top=0.84, wspace=0.25, hspace=0.34)
    header(fig, "CPPN image patterns on the disjoint test grid",
           "25 × 25 cell centers · seed 0 fixed in advance · winner selected on the 12 × 12 training grid")
    fields = []
    for experiment in EXPERIMENTS[:2]:
        rows = images[(experiment, 0)]
        target = matrix(rows, 25, "row", "column", "target")
        prediction = matrix(rows, 25, "row", "column", "prediction")
        fields.append((target, prediction, np.abs(prediction - target)))
    error_max = max(0.1, math.ceil(max(field[2].max() for field in fields) * 10) / 10)
    panels, bars = [], []
    for row, (name, row_fields) in enumerate(zip(("Regular", "Less regular"), fields)):
        for column, (values, title) in enumerate(zip(row_fields, (f"{name} target", "Seed 0 prediction", "Absolute error"))):
            ax = fig.add_subplot(grid[row, column])
            panels.append(ax)
            view = heatmap(ax, values, f"({chr(97 + 3 * row + column)}) {title}",
                           "RdBu_r" if column < 2 else "magma",
                           -1 if column < 2 else 0, 1 if column < 2 else error_max)
            ax.set_xlabel("x coordinate")
            if column == 0:
                ax.set_ylabel("y coordinate")
            if row == 0 and column in (1, 2):
                bars.append(view)
    fig.canvas.draw()
    for view, first, last, label in ((bars[0], 3, 4, "Value"), (bars[1], 5, 5, "Absolute error")):
        left, right = panels[first].get_position().x0, panels[last].get_position().x1
        colorbar = fig.colorbar(view, cax=fig.add_axes([left, 0.145, right - left, 0.016]),
                               orientation="horizontal")
        colorbar.set_label(label, labelpad=3)
        colorbar.outline.set_linewidth(0.5)
    errors = [runs[(experiment, 0)]["test_mse"] for experiment in EXPERIMENTS[:2]]
    fig.text(0.065, 0.054, f"Seed 0 test MSE: regular {errors[0]:.6f}; less regular {errors[1]:.6f}.", fontsize=10)
    fig.text(0.065, 0.022, "Both image rows share value and error scales. Every displayed test coordinate differs from the training coordinates.",
             fontsize=9, color=MUTED)
    save(fig, output, "image_patterns")


def substrate_figure(runs, weights, output):
    fig = plt.figure(figsize=(9.8, 8.5))
    grid = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.045], left=0.11, right=0.89,
                           bottom=0.15, top=0.84, hspace=0.37, wspace=0.30)
    header(fig, "HyperNEAT resolution transfer",
           "One training-selected CPPN · 5 → 9 nodes per layer · seed 0 fixed in advance")
    for row, size in enumerate((5, 9)):
        rows = weights[("hyperneat", 0, size)]
        metric = "train_mse" if size == 5 else "test_mse"
        error = runs[("hyperneat", 0)][metric]
        titles = (f"Target · {size} × {size} weights", f"Seed 0 · MSE {error:.6f}")
        edge = 1 + 1 / (size - 1)  # Pixels are centered on substrate positions, including +/-1.
        for column, key in enumerate(("expected", "weight")):
            ax = fig.add_subplot(grid[row, column])
            values = matrix(rows, size, "target", "source", key)
            view = heatmap(ax, values, f"({chr(97 + 2 * row + column)}) {titles[column]}",
                           "RdBu_r", -1, 1, (-edge, edge, -edge, edge))
            ax.set_xlabel("Source x")
            ax.set_ylabel("Target x")
    colorbar = fig.colorbar(view, cax=fig.add_subplot(grid[:, 2]))
    colorbar.set_label("Connection weight")
    colorbar.outline.set_linewidth(0.5)
    fig.text(0.065, 0.073, "The 9-node grid uses the same target rule and includes the original coordinates.", fontsize=10)
    fig.text(0.065, 0.037, "Rows are output nodes; columns are input nodes. MSE averages all 25 or 81 connection weights.",
             fontsize=9, color=MUTED)
    save(fig, output, "substrate_transfer")


def attention_figure(attention, output):
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6.1))
    fig.subplots_adjust(left=0.09, right=0.96, bottom=0.24, top=0.77, wspace=0.28)
    header(fig, "Attention transfer across background patterns",
           "Training-selected controllers · 16 images per condition · all five independent seeds")
    conditions = ("train", "changed_background")
    labels = ("Training backgrounds", "Changed backgrounds")
    values = {condition: np.array([attention_metrics(attention[(seed, condition)]) for seed in SEEDS])
              for condition in conditions}
    for column, (ax, title, ylabel) in enumerate(zip(
            axes, ("Coordinate error", "Patch selection"),
            ("Coordinate MSE (row and column)", "Top-1 patch accuracy (%)"))):
        for seed in SEEDS:
            ax.plot([seed - 0.12, seed + 0.12], [values[c][seed, column] for c in conditions],
                    color="#A7B0BA", linewidth=1.2, zorder=1)
        for condition, label, shift, color, marker in zip(
                conditions, labels, (-0.12, 0.12), (COLORS[0], COLORS[4]), ("o", "D")):
            ax.scatter(np.array(SEEDS) + shift, values[condition][:, column], label=label,
                       marker=marker, s=48, color=color, edgecolors="white", linewidth=0.7, zorder=3)
        ax.set_xticks(SEEDS)
        ax.set_xlim(-0.5, 4.5)
        ax.set_xlabel("Optimizer seed")
        ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(97 + column)}) {title}", loc="left")
        ax.grid(axis="y")
    if all(np.all(values[condition][:, 0] > 0) for condition in conditions):
        axes[0].set_yscale("log")
        axes[0].set_ylabel("Coordinate MSE (log scale)")
        axes[0].yaxis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5)))
        axes[0].yaxis.set_major_formatter(LogFormatterSciNotation(
            labelOnlyBase=False, minor_thresholds=(math.inf, math.inf)))
    axes[1].set_ylim(-3, 108)
    axes[1].set_yticks([0, 25, 50, 75, 100])
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(0.53, 0.874), ncol=2)
    fig.text(0.065, 0.135, "Pairs show each seed under both conditions; MSE and top-1 accuracy are recomputed from the saved samples.", fontsize=9)
    fig.text(0.065, 0.092, "Top-1 compares the selected patch with the target patch. Target shape and locations are unchanged between conditions.",
             fontsize=9, color=MUTED)
    if all(np.array_equal(values["train"][:, metric], values["changed_background"][:, metric]) for metric in (0, 1)):
        fig.text(0.065, 0.049, "For these recorded cases, both conditions have identical scores for every seed.", fontsize=9, color=MUTED)
    save(fig, output, "attention_transfer")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=ROOT / "results/ch04", help="directory containing the complete CSV study")
    parser.add_argument("--output", type=Path, help="figure directory; defaults to --input")
    args = parser.parse_args()
    directory = args.input.resolve()
    output = (args.output or directory).resolve()
    runs, curves, images, weights, attention = load_study(directory)
    output.mkdir(parents=True, exist_ok=True)
    style()
    learning_figure(curves, output)
    image_figure(runs, images, output)
    substrate_figure(runs, weights, output)
    attention_figure(attention, output)
    print(f"Validated 20 runs; saved four PNG/SVG figure pairs to {output}")


if __name__ == "__main__":
    main()
