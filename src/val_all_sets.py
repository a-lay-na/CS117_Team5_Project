# val_all_sets.py
"""This script scores the pretrained and the merged fine-tuned model on the merged (all three games) test split.

It runs Ultralytics `yolo val` (person class only) on data/all_sets/images/test for both models and saves the recall,
precision and mAP of each to results/all_sets/all_sets_test_yolo_val.json. These are the 42.1% -> 58.9% recall numbers
of our "Experimental result" (one model fine-tuned on all three games merged).

Example:
    python src/val_all_sets.py
"""

import argparse
import json
import tempfile
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(ROOT / "data/all_sets"), help="folder with images/ and labels/ splits")
    parser.add_argument("--finetuned", default=str(ROOT / "results/training/all_sets/runs/detect/train/weights/best.pt"))
    parser.add_argument("--out", default=str(ROOT / "results/all_sets/all_sets_test_yolo_val.json"))
    args = parser.parse_args()

    summary = {}
    with tempfile.TemporaryDirectory() as tmp:
        data = Path(tmp) / "data.yaml"  # absolute path, so it runs from any folder
        data.write_text(f"path: {Path(args.data).resolve().as_posix()}\ntrain: images/train\nval: images/val\n"
                        f"test: images/test\nnames:\n  0: person\n  1: not person\n")
        for name, model in [("pretrained", "yolo11n.pt"), ("finetuned", args.finetuned)]:
            m = YOLO(model).val(data=str(data), split="test", classes=[0], plots=False, project=tmp, name=name,
                                verbose=False)
            summary[name] = {"model": Path(model).relative_to(ROOT).as_posix() if Path(model).is_absolute() else model,
                             "recall": round(float(m.box.mr), 4), "precision": round(float(m.box.mp), 4),
                             "mAP50": round(float(m.box.map50), 4), "mAP50-95": round(float(m.box.map), 4)}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
