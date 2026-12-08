"""Plots person recall before and after fine-tuning on the merged (all three games) test set.

Numbers come from the `person` row of `yolo val` on the test split, run from the data/all_sets folder:

    yolo detect val model=yolo11n.pt data=data.yaml split=test classes=0 plots=True name=baseline
    yolo detect val model=../../results/training/all_sets/runs/detect/train/weights/best.pt data=data.yaml split=test classes=0 plots=True name=finetune_test

Edit PRETRAINED and FINETUNED below if you rerun, then draw the chart from the repo root:

    python src/plot_allset_recall.py
"""

from pathlib import Path

import matplotlib.pyplot as plt

OUTPUT = Path("results/all_three_recall.png")
INSTANCES = 107  # labeled people in the test set
PRETRAINED, FINETUNED = 0.421, 0.589  # R column, person row

BLUE, ORANGE = "#2a78d6", "#eb6834"
GRAY, INK = "#8a8984", "#0b0b0b"
plt.rcParams["font.size"] = 18  # slide text must be 18 pt or bigger


def main():
    fig, ax = plt.subplots(figsize=(6, 4.15), dpi=200)
    bars = [("Pretrained\n(before)", PRETRAINED, BLUE), ("Fine-tuned\n(after)", FINETUNED, ORANGE)]
    for i, (_, recall, color) in enumerate(bars):
        ax.bar(i, recall * 100, width=0.6, color=color, zorder=2)
        ax.text(i, recall * 100 + 1.5, f"{recall * 100:.1f}%\n{round(recall * INSTANCES)}/{INSTANCES}",
                ha="center", va="bottom", color=INK, linespacing=1.1, zorder=3)

    ax.set_xticks(range(len(bars)), [label for label, _, _ in bars])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Person recall (%)", color=INK)
    ax.grid(axis="y", color="#e4e3df", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRAY)
    fig.tight_layout()
    fig.savefig(OUTPUT)
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()