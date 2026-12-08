import argparse
import shutil
from pathlib import Path

from PIL import Image

PERSON_CLASSES = {1, 2, 3}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="unzipped WiderPerson folder")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="val")
    args = ap.parse_args()

    root, out = Path(args.root), Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    stems = [Path(l.strip()).stem for l in (root / f"{args.split}.txt").read_text().splitlines() if l.strip()]
    n_img = n_box = 0
    for stem in stems:
        img_path = root / "Images" / f"{stem}.jpg"
        ann_path = root / "Annotations" / f"{stem}.jpg.txt"
        if not ann_path.exists():
            ann_path = root / "Annotations" / f"{stem}.txt"
        if not img_path.exists() or not ann_path.exists():
            print("skipping", stem)
            continue

        w, h = Image.open(img_path).size
        shutil.copy(img_path, out / "images" / img_path.name)

        lines = []
        for line in ann_path.read_text().splitlines()[1:]:
            parts = line.split()
            if len(parts) != 5 or int(parts[0]) not in PERSON_CLASSES:
                continue
            x1, y1, x2, y2 = (float(v) for v in parts[1:])
            x1, x2 = max(0, x1), min(w, x2)
            y1, y2 = max(0, y1), min(h, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            lines.append(f"0 {(x1+x2)/2/w:.6f} {(y1+y2)/2/h:.6f} {(x2-x1)/w:.6f} {(y2-y1)/h:.6f}")
        (out / "labels" / f"{stem}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
        n_img += 1
        n_box += len(lines)
    print(f"Wrote {n_img} images and {n_box} person boxes to {out}")


if __name__ == "__main__":
    main()