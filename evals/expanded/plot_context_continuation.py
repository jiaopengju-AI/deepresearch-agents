"""Render the 450-token comparison from the recorded replay JSONL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

METHODS = {
    "v2": "v2 summary",
    "v3": "v3 hierarchical",
    "mask": "Mask",
    "state_only": "Recall off",
    "state_recovery": "v4 recall on",
}


def draw(rows, output):
    rows = [r for r in rows if r["split"] == "holdout" and r["budget"] == 450]
    series = [[r for r in rows if r["method"] == method] for method in METHODS]
    if any(len(group) != 80 for group in series):
        raise ValueError("Expected 80 held-out cases for each of the five methods")
    evidence = [sum(row["evidence_complete"] for row in group) for group in series]
    tokens = [mean(row["input_tokens"] for row in group) for group in series]
    colors = ["#8595AE"] * 4 + ["#1466A8"]
    font = FontProperties(family="DejaVu Sans")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.35), layout="constrained")
    fig.suptitle(
        "DeepResearch context replay  |  450-token budget", fontsize=17, fontweight="bold"
    )
    for ax, values, title, upper, labels in (
        (
            axes[0],
            evidence,
            "Required evidence present",
            93,
            [f"{x}/80" for x in evidence],
        ),
        (
            axes[1],
            tokens,
            "Mean estimated input tokens",
            500,
            [f"{x:.1f}" for x in tokens],
        ),
    ):
        bars = ax.barh(list(METHODS.values()), values, color=colors, height=0.55)
        ax.bar_label(bars, labels=labels, padding=5, fontproperties=font, fontsize=10)
        ax.set_title(title, loc="left", pad=11, fontsize=12, fontweight="bold")
        ax.set_xlim(0, upper)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=0.2)
        ax.tick_params(axis="both", length=0, pad=6)
        ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    fig.supxlabel(
        "80 held-out replays  |  v2 / v3 use an extractive fixture  |  No answer-quality score",
        fontsize=9,
    )
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = [
        json.loads(line)
        for line in args.results.read_text(encoding="utf8").splitlines()
    ]
    draw(rows, args.output)


if __name__ == "__main__":
    main()
