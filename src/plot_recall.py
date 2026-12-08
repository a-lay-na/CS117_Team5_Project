# plot_recall.py
"""This script draws our two result charts of YOLO11n person-detection recall.

1. results/recall_results.png: recall before and after fine-tuning, per dataset. All numbers come from
   results/recall_numbers.csv, one row per dataset and model, named like the folders in results/ (WiderPerson, Valorant,
   Roblox, Wuthering_Waves) and drawn in that order. Each row copies "recall", "labeled_people" and "images" from the
   held-out test summary that src/evaluation_recall.py saved, e.g. results/Roblox/roblox_test_finetuned.json.
2. results/recall_by_size.png: pretrained recall for small, medium and large people, per dataset, so real people and
   game characters are compared at the same size. It reads the per-person CSV that src/evaluation_recall.py
   writes for each dataset (listed in SIZES below).

Anything still missing shows as a dashed "INPUT" bar. Run `python src/plot_recall.py` from the repo root.
"""

import csv
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

NUMBERS = Path("results/recall_numbers.csv")
OUTPUT = Path("results/recall_results.png")
MODELS = [  # (model column value, legend label, color)
    ("pretrained", "Pretrained (before)", "#2a78d6"),
    ("finetuned", "Fine-tuned (after)", "#eb6834"),
]
SIZES = [  # (legend label, per-person CSV from evaluation_recall.py run with the pretrained model, color)
    ("WiderPerson (real)", "results/WiderPerson/widerperson_validation_boxes.csv", "#6250d6"),
    ("Valorant", "results/Valorant/valorant_boxes.csv", "#1baf7a"),
    ("Roblox", "results/Roblox/roblox_boxes.csv", "#eda100"),
    ("Wuthering Waves", "results/Wuthering_Waves/wuthering_waves_boxes.csv", "#e87ba4"),
]
SIZE_BINS = [  # (lowest box height as a share of image height, x-axis label)
    (0.0, "Small\n(under 10% of image height)"),
    (0.1, "Medium\n(10–30%)"),
    (0.3, "Large\n(30% or more)"),
]
SIZE_OUTPUT = Path("results/recall_by_size.png")
GRAY, INK, MUTED = "#8a8984", "#0b0b0b", "#52514e"
plt.rcParams["font.size"] = 18  # slide text must be 18 pt or bigger


def draw_bar(ax, x, width, color, recall=None, label=""):
    """Draw one recall bar (in %) with its label on top, or a dashed "INPUT" bar when recall is None."""
    if recall is None:
        ax.bar(x, 100, width=width, fill=False, edgecolor=GRAY, linestyle="--", linewidth=1.5, zorder=2)
        ax.text(x, 50, "INPUT", ha="center", va="center", color=MUTED, fontweight="bold", rotation=90, zorder=3)
    else:
        ax.bar(x, recall, width=width, color=color, zorder=2)
        ax.text(x, recall + 1.5, label, ha="center", va="bottom", color=INK, linespacing=1.1, zorder=3)


def finish(fig, ax, labels, handles, output):
    """Apply the shared axis styling and legend, then save the chart."""
    ax.set_xticks(range(len(labels)), labels)
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Person recall (%)", color=INK)
    ax.legend(handles=handles, frameon=False, ncol=len(handles), loc="upper left", bbox_to_anchor=(0, 1.12))
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    fig.tight_layout()
    fig.savefig(output)
    print(f"Saved {output}")


def plot_finetuning():
    rows = list(csv.DictReader(NUMBERS.open(encoding="utf-8-sig")))  # utf-8-sig also reads CSVs saved by Excel
    datasets = list(dict.fromkeys(r["dataset"] for r in rows))  # keeps the CSV order
    fig, ax = plt.subplots(figsize=(12.33, 4.15), dpi=200)  # the chart area of the slide template, so text stays 18 pt
    for i, dataset in enumerate(datasets):
        models = [m for m in MODELS if any(r["dataset"] == dataset and r["model"] == m[0] for r in rows)]
        for j, (model, _, color) in enumerate(models):
            row = next(r for r in rows if r["dataset"] == dataset and r["model"] == model)
            x = i + (j - (len(models) - 1) / 2) * 0.42
            if row["R"].strip():
                recall, people = float(row["R"]) * 100, int(row["instances"])
                draw_bar(ax, x, 0.38, color, recall, f"{recall:.1f}%\n{round(recall * people / 100):,}/{people:,}")
            else:
                draw_bar(ax, x, 0.38, color)
    labels = [d.replace("_", " ") + ("\n(real people)" if d == "WiderPerson" else "") for d in datasets]
    finish(fig, ax, labels, [Patch(color=c, label=label) for _, label, c in MODELS], OUTPUT)


def plot_by_size():
    fig, ax = plt.subplots(figsize=(12.33, 4.15), dpi=200)
    for j, (_, path, color) in enumerate(SIZES):
        found, people = [0] * len(SIZE_BINS), [0] * len(SIZE_BINS)
        if Path(path).exists():
            for r in csv.DictReader(open(path)):
                b = sum(float(r["box_h_frac"]) >= low for low, _ in SIZE_BINS) - 1
                found[b] += int(r["detected"])
                people[b] += 1
        for i in range(len(SIZE_BINS)):
            x = i + (j - (len(SIZES) - 1) / 2) * 0.235
            if not Path(path).exists():
                draw_bar(ax, x, 0.215, color)
            elif people[i]:
                n = f"{people[i] / 1000:.1f}k" if people[i] >= 1000 else str(people[i])
                draw_bar(ax, x, 0.215, color, 100 * found[i] / people[i], f"{100 * found[i] / people[i]:.0f}%\n{n}")
            else:
                ax.text(x, 2, "none", ha="center", va="bottom", color=MUTED, rotation=90)
    finish(fig, ax, [label for _, label in SIZE_BINS], [Patch(color=c, label=label) for label, _, c in SIZES],
           SIZE_OUTPUT)


if __name__ == "__main__":
    plot_finetuning()
    plot_by_size()
