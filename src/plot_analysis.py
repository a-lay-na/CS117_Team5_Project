# plot_analysis.py
"""This script draws three analysis charts of what fine-tuning changed, from outputs already saved in results/.

1. results/precision_false_detections.png: precision and false detections per test image, before and after fine-tuning,
   per game. Recall alone hides whether the fine-tuned model also boxes more things that are not characters.
2. results/recall_by_size_finetuning.png: test-set recall for small, medium and large characters before and after
   fine-tuning, with the three games' test sets pooled (108 characters), so each size bin has enough people to compare.
3. results/training_curves.png: validation recall after every training epoch for each fine-tuned model.

Run it from the repo root:

    python src/plot_analysis.py
"""

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

GAMES = [  # (label, results folder, test summary prefix, training log, line color)
    ("Valorant", "Valorant", "valorant_test", "results/Valorant/finetune_training_log.csv", "#1baf7a"),
    ("Roblox", "Roblox", "roblox_test", "results/Roblox/finetune_training_log.csv", "#eda100"),
    ("Wuthering Waves", "Wuthering_Waves", "wuwa_test",
     "results/training/wuthering_waves/mlruns/1/5d1c0c2a6f30416e9136eba9fde79ae0/artifacts/results.csv", "#e87ba4"),
]
MERGED_LOG = ("All three merged", "results/training/all_sets/runs/detect/train/results.csv", "#6250d6")
MODELS = [("pretrained", "Pretrained (before)", "#2a78d6"), ("finetuned", "Fine-tuned (after)", "#eb6834")]
SIZE_BINS = [(0.0, "Small\n(under 10% of image height)"), (0.1, "Medium\n(10–30%)"), (0.3, "Large\n(30% or more)")]
GRAY, INK, MUTED, GRID = "#8a8984", "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams["font.size"] = 16


def style(ax, ylabel, ymax=None):
    """Apply the shared recessive axis styling."""
    if ymax:
        ax.set_ylim(0, ymax)
    ax.set_ylabel(ylabel, color=INK)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)


def paired_bars(ax, values, fmt, top):
    """Draw before/after bars for each game. values[game][model] -> number."""
    for i, (game, *_) in enumerate(GAMES):
        for j, (model, _, color) in enumerate(MODELS):
            v = values[game][model]
            x = i + (j - 0.5) * 0.4
            ax.bar(x, v, width=0.37, color=color, zorder=2)
            ax.text(x, v + top * 0.015, fmt(v), ha="center", va="bottom", color=INK, zorder=3)
    ax.set_xticks(range(len(GAMES)), [g[0].replace(" ", "\n") for g in GAMES])


def plot_precision():
    summaries = {g: {m: json.loads(Path(f"results/{folder}/{prefix}_{m}.json").read_text()) for m, *_ in MODELS}
                 for g, folder, prefix, *_ in GAMES}
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 5), dpi=200)
    paired_bars(left, {g: {m: s[m]["precision"] * 100 for m in s} for g, s in summaries.items()}, lambda v: f"{v:.0f}%", 115)
    style(left, "Precision (%)", 115)
    left.set_title("Share of YOLO's boxes that are real characters", color=INK, fontsize=16)
    paired_bars(right, {g: {m: s[m]["false_detections_per_image"] for m in s} for g, s in summaries.items()},
                lambda v: f"{v:.2f}", 1.6)
    style(right, "False detections per image", 1.6)
    right.set_title("Boxes on things that are not characters", color=INK, fontsize=16)
    fig.legend(handles=[Patch(color=c, label=label) for _, label, c in MODELS], frameon=False, ncol=2,
               loc="upper center")
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "results/precision_false_detections.png")


def plot_size():
    found = {m: [0] * len(SIZE_BINS) for m, *_ in MODELS}
    people = {m: [0] * len(SIZE_BINS) for m, *_ in MODELS}
    for _, folder, prefix, *_ in GAMES:
        for m, *_ in MODELS:
            for r in csv.DictReader(open(f"results/{folder}/{prefix}_{m}_boxes.csv")):
                b = sum(float(r["box_h_frac"]) >= low for low, _ in SIZE_BINS) - 1
                found[m][b] += int(r["detected"])
                people[m][b] += 1
    fig, ax = plt.subplots(figsize=(12, 4.6), dpi=200)
    for j, (m, _, color) in enumerate(MODELS):
        for i in range(len(SIZE_BINS)):
            recall = 100 * found[m][i] / people[m][i]
            x = i + (j - 0.5) * 0.4
            ax.bar(x, recall, width=0.37, color=color, zorder=2)
            ax.text(x, recall + 1.5, f"{recall:.0f}%\n{found[m][i]}/{people[m][i]}", ha="center", va="bottom",
                    color=INK, linespacing=1.1, zorder=3)
    ax.set_xticks(range(len(SIZE_BINS)), [label for _, label in SIZE_BINS])
    style(ax, "Test recall (%)", 125)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.legend(handles=[Patch(color=c, label=label) for _, label, c in MODELS], frameon=False, ncol=2,
              loc="upper left", bbox_to_anchor=(0, 1.1))
    fig.tight_layout()
    save(fig, "results/recall_by_size_finetuning.png")


def plot_training():
    fig, ax = plt.subplots(figsize=(12, 5), dpi=200)
    ends = []
    for label, log, color in [(g[0], g[3], g[4]) for g in GAMES] + [MERGED_LOG]:
        rows = list(csv.DictReader(open(log)))
        epochs = [int(r["epoch"]) for r in rows]
        recall = [100 * float(r["metrics/recall(B)"]) for r in rows]
        ax.plot(epochs, recall, color=color, linewidth=2, label=label, zorder=2)
        ends.append([recall[-1], recall[-1], epochs[-1], label])
    ends.sort(reverse=True)
    for above, below in zip(ends, ends[1:]):  # push end labels apart so they never overlap
        below[1] = min(below[1], above[1] - 6)
    for final, y, epoch, label in ends:
        ax.text(epoch + 0.8, y, f"{label} {final:.0f}%", color=MUTED, va="center", fontsize=13)
    style(ax, "Validation recall (%)", 105)
    ax.set_xlabel("Training epoch", color=INK)
    ax.set_xlim(0, 66)
    ax.tick_params(axis="x", length=3)
    ax.legend(frameon=False, ncol=4, loc="upper left", bbox_to_anchor=(0, 1.12), fontsize=13)
    fig.tight_layout()
    save(fig, "results/training_curves.png")


def save(fig, path):
    fig.savefig(path)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    plot_precision()
    plot_size()
    plot_training()
