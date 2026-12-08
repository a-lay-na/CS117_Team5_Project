from pathlib import Path
import cv2
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL = ROOT / "results/training/wuthering_waves/runs/detect/train/weights/best.pt"   # use yolo11n.pt for the baseline
OUT = ROOT / "results/Wuthering_Waves/misses_finetune"                  # change the name per model
CONF, IOU_T = 0.25, 0.5
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

root = ROOT / "data/wuthering_waves"
model = YOLO(MODEL)
OUT.mkdir(exist_ok=True)

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union else 0

GREEN, RED, YELLOW = (0, 200, 0), (0, 0, 255), (0, 220, 255)
tot_gt = tot_hit = 0

img_paths = sorted(p for p in (root / "images/test").iterdir() if p.suffix.lower() in IMG_EXTS)

for img_path in img_paths:
    img = cv2.imread(str(img_path))
    if img is None:
        print(f"SKIPPED (could not read): {img_path.name}")
        continue
    h, w = img.shape[:2]

    lbl_path = root / "labels/test" / f"{img_path.stem}.txt"
    if not lbl_path.exists():
        print(f"SKIPPED (no label file): {img_path.name}")
        continue

    gts = []
    for line in lbl_path.read_text().splitlines():
        if not line.strip():
            continue
        c, cx, cy, bw, bh = map(float, line.split()[:5])
        if int(c) == 0:
            gts.append([(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h])

    r = model.predict(img_path, classes=[0], conf=CONF, verbose=False)[0]
    order = r.boxes.conf.argsort(descending=True)          # match confident boxes first
    preds = [r.boxes.xyxy[i].tolist() for i in order]

    matched_gt, matched_pred = set(), set()
    for pi, p in enumerate(preds):
        best, best_iou = None, IOU_T
        for gi, g in enumerate(gts):
            if gi in matched_gt:
                continue
            v = iou(p, g)
            if v >= best_iou:
                best, best_iou = gi, v
        if best is not None:
            matched_gt.add(best)
            matched_pred.add(pi)

    for gi, g in enumerate(gts):                            # labels: green hit, red miss
        color = GREEN if gi in matched_gt else RED
        cv2.rectangle(img, (int(g[0]), int(g[1])), (int(g[2]), int(g[3])), color, 3)
    for pi, p in enumerate(preds):                          # unmatched predictions: yellow
        if pi not in matched_pred:
            cv2.rectangle(img, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), YELLOW, 2)

    tot_gt += len(gts)
    tot_hit += len(matched_gt)
    print(f"{img_path.name}: found {len(matched_gt)}/{len(gts)}, "
          f"false positives {len(preds) - len(matched_pred)}")
    cv2.imwrite(str(OUT / img_path.name), img)

if tot_gt:
    print(f"TOTAL recall at conf={CONF}: {tot_hit}/{tot_gt} = {tot_hit/tot_gt:.3f}")
print(f"Annotated images saved to: {OUT.resolve()}")