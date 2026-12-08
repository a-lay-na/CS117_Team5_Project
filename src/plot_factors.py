# plot_factors.py
"""This script draws one example test screenshot for each factor that decides whether YOLO finds a game character.

For each example it runs the named model (conf 0.25), matches boxes to our labels the same way as evaluation_recall.py
(IoU >= 0.5), and draws found characters in green, missed characters in red, and false detections in orange. Images go
to results/factors/. Run it from the repo root (Valorant needs `python src/finetune_valorant.py --no-train` first):

    python src/plot_factors.py
"""

from pathlib import Path

from PIL import Image, ImageDraw
from ultralytics import YOLO

from evaluation_recall import load_labels, match

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "factors"
PRETRAINED = "yolo11n.pt"
FINETUNED = {
    "valorant": ROOT / "results/checkpoints/valorant_finetuned.pt",
    "roblox": ROOT / "results/checkpoints/roblox_finetuned.pt",
    "wuthering_waves": ROOT / "results/training/wuthering_waves/mlruns/1/5d1c0c2a6f30416e9136eba9fde79ae0/artifacts/weights/best.pt",
}
TEST = {  # test images and labels of each game
    "valorant": ROOT / "data/valorant/split/{}/test",
    "roblox": ROOT / "data/roblox/{}/test",
    "wuthering_waves": ROOT / "data/wuthering_waves/{}/test",
}
EXAMPLES = [  # (output name, game, image stem, model: "pretrained" or "finetuned")
    ("size_small_missed", "valorant", "valorant116", "pretrained"),
    ("size_small_found_after_finetuning", "valorant", "valorant116", "finetuned"),
    ("size_large_found", "valorant", "valorant_255", "pretrained"),
    ("size_crowd_of_tiny_characters", "wuthering_waves", "wuwa199", "pretrained"),
    ("occlusion_crowding", "roblox", "roblox108", "finetuned"),
    ("visibility_cut_off_by_frame", "roblox", "roblox121", "finetuned"),
    ("pose_and_camera_angle", "wuthering_waves", "wuwa224", "finetuned"),
    ("false_detection_teammate_outline", "valorant", "valorant115", "pretrained"),
]
GREEN, RED, ORANGE = (40, 200, 90), (235, 50, 50), (255, 150, 0)
WIDTH = 960  # saved width in pixels


def draw(game, stem, which):
    images, labels = (Path(str(TEST[game]).format(k)) for k in ("images", "labels"))
    path = images / f"{stem}.jpg"
    model = YOLO(PRETRAINED if which == "pretrained" else str(FINETUNED[game]))
    result = model.predict(path, classes=[0], conf=0.25, verbose=False)[0]
    img = Image.open(path).convert("RGB")
    gt = load_labels(labels / f"{stem}.txt", *img.size)
    pred = result.boxes.xyxy.cpu().numpy()
    found = match(gt, pred, 0.5)
    used = match(pred, gt, 0.5)  # the same pairing seen from the predictions' side: which boxes hit a character
    line = max(3, img.width // 250)
    d = ImageDraw.Draw(img)
    for box, hit in zip(pred, used):
        if not hit:
            d.rectangle(box.tolist(), outline=ORANGE, width=line)
    for box, hit in zip(gt, found):
        d.rectangle(box.tolist(), outline=GREEN if hit else RED, width=line)
    img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    return img, int(found.sum()), len(gt), int(len(pred) - used.sum())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for name, game, stem, which in EXAMPLES:
        img, hits, people, false = draw(game, stem, which)
        img.save(OUT / f"{name}.jpg", quality=90)
        print(f"{name:36s} {stem:14s} {which:10s} found {hits}/{people}, false detections {false}")


if __name__ == "__main__":
    main()
