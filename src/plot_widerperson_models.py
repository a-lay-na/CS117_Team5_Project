# plot_widerperson_models.py
"""This script plots real-person (WiderPerson) recall of the pretrained model and of each fine-tuned model.

It reads the summaries that src/evaluation_recall.py saved for the 1,000 WiderPerson validation images: the
pretrained baseline in results/WiderPerson/ and each game's fine-tuned model in results/WiderPerson_finetuned/.
Run it from the repo root:

    python src/plot_widerperson_models.py
"""

import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Patch

OUTPUT = Path("results/recall_widerperson_models.png")
BARS = [  # (x-axis label, summary JSON from evaluation_recall.py)
    ("Pretrained\n(baseline)", "results/WiderPerson/widerperson_validation.json"),
    ("Valorant", "results/WiderPerson_finetuned/widerperson_valorant.json"),
    ("Roblox", "results/WiderPerson_finetuned/widerperson_roblox.json"),
    ("Wuthering\nWaves", "results/WiderPerson_finetuned/widerperson_wuthering_waves.json"),
    ("All three", "results/WiderPerson_finetuned/widerperson_all_three.json"),
]
BLUE, ORANGE = "#2a78d6", "#eb6834"
GRAY, INK = "#8a8984", "#0b0b0b"
plt.rcParams["font.size"] = 18  # slide text must be 18 pt or bigger


def main():
    fig, ax = plt.subplots(figsize=(12.33, 4.5), dpi=200)
    for i, (_, path) in enumerate(BARS):
        s = json.loads(Path(path).read_text())
        recall = s["recall"] * 100
        ax.bar(i, recall, width=0.7, color=BLUE if i == 0 else ORANGE, zorder=2)
        ax.text(i, recall + 1.5, f"{recall:.1f}%\n{s['detected']:,}/{s['labeled_people']:,}", ha="center",
                va="bottom", color=INK, linespacing=1.1, zorder=3)
        if i == 0:
            ax.axhline(recall, color=BLUE, linestyle="--", linewidth=1.2, zorder=1)

    ax.set_xticks(range(len(BARS)), [label for label, _ in BARS])
    ax.tick_params(axis="x", length=0)
    ax.set_ylim(0, 118)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_ylabel("Person recall (%)", color=INK)
    handles = [Patch(color=BLUE, label="Pretrained"), Patch(color=ORANGE, label="Fine-tuned on game screenshots")]
    ax.legend(handles=handles, frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(0, 1.12))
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
