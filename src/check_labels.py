"""Draw YOLO labels on random images so a human can confirm the boxes line up.

Images are read with ultralytics' own imread (the same loader used in training),
so EXIF orientation is handled exactly as the model will see it.
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path

import cv2
import yaml
from PIL import Image
from ultralytics.utils.patches import imread

# BGR colours per class index (plastic, paper, metal, glass, other)
COLORS = [(255, 128, 0), (0, 200, 255), (180, 180, 180), (60, 220, 60), (200, 0, 200)]
IMG_EXTS = {".jpg", ".jpeg", ".png"}
EXIF_ORIENTATION_TAG = 0x0112


def exif_orientation(path: Path) -> int:
    with Image.open(path) as im:
        return int(im.getexif().get(EXIF_ORIENTATION_TAG, 1) or 1)


def draw_labels(img, label_path: Path, names: dict[int, str]):
    h, w = img.shape[:2]
    thick = max(2, round(max(h, w) / 400))
    n = 0
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            cls, cx, cy, bw, bh = line.split()
            cls = int(cls)
            cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
            p1 = (int(cx - bw / 2), int(cy - bh / 2))
            p2 = (int(cx + bw / 2), int(cy + bh / 2))
            color = COLORS[cls % len(COLORS)]
            cv2.rectangle(img, p1, p2, color, thick)
            cv2.putText(img, names.get(cls, str(cls)), (p1[0], max(p1[1] - 2 * thick, 12 * thick)),
                        cv2.FONT_HERSHEY_SIMPLEX, thick / 2.5, color, thick)
            n += 1
    return img, n


def main() -> None:
    p = argparse.ArgumentParser(description="Draw YOLO boxes on random images for a visual label check.")
    p.add_argument("--data", type=Path, default=Path("data/yolo/data.yaml"))
    p.add_argument("--split", default="train", choices=["train", "val", "test"])
    p.add_argument("--n", type=int, default=10, help="number of random images to render")
    p.add_argument("--extra-rotated", type=int, default=3,
                   help="also render this many EXIF-rotated images (saved as rotated_*.jpg)")
    p.add_argument("--out", type=Path, default=Path("outputs/label_check"))
    p.add_argument("--max-side", type=int, default=1280, help="resize saved images to this longest side")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    cfg = yaml.safe_load(args.data.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    names = {int(k): v for k, v in cfg["names"].items()}
    img_dir = root / cfg[args.split]
    lbl_dir = root / cfg[args.split].replace("images", "labels", 1)

    images = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
    random.seed(args.seed)
    sample = random.sample(images, min(args.n, len(images)))
    rotated = [f for f in images if f not in sample and exif_orientation(f) != 1]
    extra = random.sample(rotated, min(args.extra_rotated, len(rotated)))
    print(f"{len(images)} {args.split} images, {len(rotated)} EXIF-rotated candidates for extras")

    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.jpg"):
        old.unlink()
    for f in sample + extra:
        prefix = "rotated_" if f in extra else ""
        img = imread(str(f))
        img, n = draw_labels(img, lbl_dir / f"{f.stem}.txt", names)
        scale = args.max_side / max(img.shape[:2])
        if scale < 1:
            img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        out_name = f"{prefix}{f.stem}.jpg"
        cv2.imwrite(str(args.out / out_name), img)
        print(f"{out_name}: {n} boxes, EXIF orientation {exif_orientation(f)}")
    print(f"Saved {len(sample) + len(extra)} images to {args.out}")


if __name__ == "__main__":
    main()
