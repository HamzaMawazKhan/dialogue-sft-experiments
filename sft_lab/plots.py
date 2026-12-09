"""Plots read saved results; they never load or train a model."""

from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from .config import PAIRS
from .storage import read_json


def validation_curve(result):
    """Keep the lowest logged loss at each evaluated update, including endpoints."""
    points = [(0, result["initial_validation_loss"]),
              (result["updates"], result["final_validation_loss"])]
    points += [(row["step"], row["eval_loss"])
               for row in result["logs"] if "eval_loss" in row]
    curve = {}
    for step, loss in points:
        curve[step] = min(curve.get(step, float("inf")), loss)
    return curve


def plot_pair(pair, root):
    names = PAIRS[pair]
    results = [read_json(Path(root) / name / "result.json") for name in names]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    colors = ["tab:blue", "tab:orange"]
    for index, result in enumerate(results):
        name, color = result["name"], colors[index]
        train = [(row["step"], row["loss"]) for row in result["logs"] if "loss" in row]
        if train:
            steps, values = zip(*train)
            axes[0, index].plot(steps, values, color=color, alpha=0.2)
            smooth = pd.Series(values).rolling(10, min_periods=1).mean()
            axes[0, index].plot(steps, smooth, color=color)
        axes[0, index].set(
            title=f"Training: {name}",
            xlabel="Optimizer update",
            ylabel="Training objective loss",
        )
        validation = validation_curve(result)
        x, y = zip(*sorted(validation.items()))
        axes[1, 0].plot(x, y, marker=".", color=color, label=name)
        best_step, best_loss = min(validation.items(), key=lambda item: item[1])
        axes[1, 0].scatter(best_step, best_loss, marker="*", s=150,
                           color=color, edgecolors="black", linewidths=0.5, zorder=5)
    axes[1, 0].set(
        title="Common validation: original prompt, summary tokens only",
        xlabel="Optimizer update",
        ylabel="Completion-only loss",
    )
    axes[1, 0].legend()
    best = [min(validation_curve(result).items(), key=lambda item: item[1])
            for result in results]
    values = [loss for step, loss in best]
    bars = axes[1, 1].bar(names, values, color=colors)
    axes[1, 1].bar_label(
        bars, labels=[f"{loss:.3f}\nUpdate {step}" for step, loss in best], padding=4
    )
    axes[1, 1].set(
        title="Lowest recorded common validation loss",
        ylabel="Loss (lower is better)",
        ylim=(0, max(values) * 1.25),
    )
    for ax in axes.flat:
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout()
    path = Path(root) / "plots" / f"{pair}.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


def sentence_count(text):
    """A display heuristic only: abbreviations and punctuation can fool it."""
    return len([part for part in re.split(r"(?<=[.!?])\s+", text.strip()) if part])


def plot_rouge(root, count=100):
    results = [
        read_json(Path(root) / name / f"test-rouge-{count}.json")
        for name in ("baseline", "model_1_5b")
    ]
    metrics = ("rouge1", "rouge2", "rougeL")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))
    table = []
    for index, result in enumerate(results):
        for stage, offset in (("before", -0.18), ("after", 0.18)):
            values = [result[stage]["means"][key] for key in metrics]
            bars = axes[index].bar(
                np.arange(3) + offset, values, width=0.36, label=stage
            )
            axes[index].bar_label(bars, fmt="%.1f", padding=3)
            table.append(
                {
                    "run": result["name"],
                    "stage": stage,
                    **result[stage]["means"],
                    "cap_hits": result[stage]["cap_hits"],
                }
            )
        axes[index].set(title=result["name"], ylabel="Mean ROUGE F1 (0–100)")
        axes[index].legend()
        positions = np.arange(3) + (index - 0.5) * 0.15
        gains = [result["paired_gains"][key] for key in metrics]
        axes[2].vlines(
            positions,
            [g["low"] for g in gains],
            [g["high"] for g in gains],
            colors=f"C{index}",
        )
        axes[2].scatter(positions, [g["gain"] for g in gains], label=result["name"])
    upper = max(row[key] for row in table for key in metrics) * 1.2
    for ax in axes[:2]:
        ax.set_ylim(0, max(5, upper))
    axes[2].axhline(0, color="gray", linewidth=1)
    axes[2].set(
        title="SFT gains: paired 95% bootstrap intervals", ylabel="ROUGE point gain"
    )
    axes[2].legend()
    for ax in axes:
        ax.set_xticks(np.arange(3), ["ROUGE-1", "ROUGE-2", "ROUGE-L"])
        ax.grid(axis="y", alpha=0.2)
        ax.set_axisbelow(True)
    fig.tight_layout()
    path = Path(root) / "plots" / "test_rouge.png"
    path.parent.mkdir(exist_ok=True)
    fig.savefig(path, dpi=160)
    plt.close(fig)
    pd.DataFrame(table).to_csv(Path(root) / "test_rouge.csv", index=False)
    return path
