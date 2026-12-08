# finetune.py
"""This script fine-tunes yolo11n on one of our already-split datasets (Roblox, Wuthering Waves, or all three merged).

It uses the same settings as our original runs (yolo11n.pt, 50 epochs, imgsz 640, batch 16, seed 0) and saves the run to
results/training/<dataset>/rerun/, next to the original run, so the saved results are never overwritten. Valorant has
its own script (src/finetune_valorant.py), because it makes its split first.

Example:
    python src/finetune.py roblox                  # weights: results/training/roblox/rerun/weights/best.pt
    python src/finetune.py all_sets --epochs 3     # quick check
"""

import argparse
import tempfile
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
DATASETS = ["roblox", "wuthering_waves", "all_sets"]  # folders in data/, each with images/ and labels/ train/val/test


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("--epochs", type=int, default=50)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.yaml"  # absolute path, so it runs from any folder
        data.write_text(f"path: {(ROOT / 'data' / args.dataset).as_posix()}\ntrain: images/train\nval: images/val\n"
                        f"test: images/test\nnames:\n  0: person\n  1: not person\n")
        YOLO("yolo11n.pt").train(data=str(data), epochs=args.epochs, imgsz=640, batch=16, workers=0, seed=0,
                                 project=str(ROOT / "results" / "training" / args.dataset), name="rerun", exist_ok=True)


if __name__ == "__main__":
    main()
