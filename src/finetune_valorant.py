# finetune_valorant.py
"""This script splits our labeled Valorant screenshots into train/val/test and fine-tunes yolo11n on them.

The screenshots come from two clips (valorant_NNN and valorantNNN). Within each clip, frames are sorted by number and
split into contiguous blocks: the first 70% train, the next 15% val, the last 15% test. Contiguous blocks keep
near-identical neighboring frames from landing on both sides of the train/test line. Training uses the same settings
as our Roblox fine-tune (yolo11n.pt, 50 epochs, imgsz 640, batch 16, seed 0).

Example:
    python src/finetune_valorant.py
    -> data/valorant/split/{images,labels}/{train,val,test}, weights in data/valorant/split/runs/finetune/weights/best.pt
    python src/finetune_valorant.py --no-train
    -> only makes the split, so the saved weights in results/checkpoints/ can be scored on the test images
"""

import argparse
import re
import shutil
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--images", default=str(ROOT / "data/valorant/images"))
    parser.add_argument("--labels", default=str(ROOT / "data/valorant/labels"))
    parser.add_argument("--out", default=str(ROOT / "data/valorant/split"))
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--no-train", action="store_true", help="only make the train/val/test split")
    args = parser.parse_args()

    out = Path(args.out)
    clips = {}
    for img in Path(args.images).glob("*.jpg"):
        prefix, number = re.fullmatch(r"(\D+?)(\d+)", img.stem).groups()
        clips.setdefault(prefix, []).append((int(number), img))

    for prefix, frames in sorted(clips.items()):
        frames = [img for _, img in sorted(frames)]
        n_test = n_val = round(0.15 * len(frames))
        splits = {"train": frames[: len(frames) - n_val - n_test], "val": frames[len(frames) - n_val - n_test: len(frames) - n_test],
                  "test": frames[len(frames) - n_test:]}
        for split, images in splits.items():
            (out / "images" / split).mkdir(parents=True, exist_ok=True)
            (out / "labels" / split).mkdir(parents=True, exist_ok=True)
            for img in images:
                shutil.copy2(img, out / "images" / split / img.name)
                label = Path(args.labels) / f"{img.stem}.txt"
                if label.exists():  # no label file = no people in the image
                    shutil.copy2(label, out / "labels" / split / label.name)
            print(f"{prefix:10s} {split:5s} {len(images):3d} images  {images[0].stem} .. {images[-1].stem}")

    data = out / "data.yaml"
    data.write_text(f"path: {out.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: person\n")
    if args.no_train:
        return
    YOLO("yolo11n.pt").train(data=str(data), epochs=args.epochs, imgsz=640, batch=16, workers=0, seed=0,
                             project=str(out / "runs"), name="finetune", exist_ok=True)


if __name__ == "__main__":
    main()
