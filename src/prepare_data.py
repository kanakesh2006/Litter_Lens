"""Convert TACO (COCO JSON) into a 5-class YOLO detection dataset.

Steps (see PROJECT_SPEC.md, Phase 1):
  1. Dump TACO categories to outputs/taco_categories.txt
  2. Build (or load) configs/class_map.yaml: explicit category_name -> class_idx
  3. Convert COCO boxes [x, y, w, h] (pixels) -> YOLO "cls cx cy w h" (0-1),
     using the EXIF-corrected image size
  4. Skip missing images, tiny/invalid boxes (logged)
  5. Split by image 70/15/15 with random.seed(42)
  6. Copy images + write labels into data/yolo/{images,labels}/{train,val,test}
  7. Write data/yolo/data.yaml and outputs/class_distribution.csv

TACO category ids start at 0, so we do NOT use ultralytics' convert_coco
(it assumes ids start at 1).
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import yaml
from PIL import Image
from tqdm import tqdm

CLASS_NAMES = ["plastic", "paper", "metal", "glass", "other"]  # fixed order, never reorder
FALLBACK_CLASS = 4  # "other"

# Keyword rules from PROJECT_SPEC.md section 3 (case-insensitive substring match).
KEYWORDS: dict[int, list[str]] = {
    0: ["plastic bottle", "plastic bag & wrapper", "plastic film", "other plastic",
        "plastic container", "plastic lid", "plastic straw", "plastic cup",
        "plastic utensils", "squeezable tube", "styrofoam", "plastic gloves",
        "crisp packet", "six pack rings", "blister pack", "tupperware", "spread tub",
        "disposable food container"],
    1: ["paper", "carton", "paper bag", "paper cup", "paper straw", "cardboard",
        "egg carton", "pizza box", "magazine", "normal paper", "tissues",
        "wrapping paper", "toilet tube", "corrugated", "drink carton", "meal carton"],
    2: ["can", "drink can", "food can", "aerosol", "aluminium foil",
        "aluminium blister pack", "metal bottle cap", "metal lid", "pop tab", "scrap metal"],
    3: ["glass bottle", "broken glass", "glass jar", "glass cup"],
    4: ["cigarette", "food waste", "shoe", "rope & strings", "battery", "unlabeled litter"],
}

# Documented extras for names the spec table doesn't spell out.
EXTRA_KEYWORDS: dict[int, list[str]] = {
    0: ["foam",              # "Foam cup", "Foam food container" are styrofoam -> plastic
        "plastic glooves"],  # TACO's own spelling of "plastic gloves"
}

EXIF_ORIENTATION_TAG = 0x0112
SPLITS = ("train", "val", "test")

log = logging.getLogger("prepare_data")


# ---------------------------------------------------------------- class mapping
def _best_match(text: str, rules: dict[int, list[str]]) -> tuple[int, str] | None:
    """Return (class_idx, keyword) for the longest (most specific) keyword found in text."""
    text = text.lower()
    hits = [(len(kw), idx, kw) for idx, kws in rules.items() for kw in kws if kw in text]
    if not hits:
        return None
    _, idx, kw = max(hits)
    return idx, kw


def build_class_map(categories: list[dict]) -> tuple[dict[str, int], dict[str, str], list[str]]:
    """Map every TACO category name to a class index.

    Order: keyword in name -> keyword in supercategory -> extra keyword -> fallback "other".
    Returns (mapping, reason per name, list of fallback names).
    """
    mapping, reasons, fallbacks = {}, {}, []
    for cat in categories:
        name, sup = cat["name"], cat["supercategory"]
        for source, text, rules in (("name", name, KEYWORDS),
                                    ("supercategory", sup, KEYWORDS),
                                    ("extra", name, EXTRA_KEYWORDS)):
            hit = _best_match(text, rules)
            if hit:
                mapping[name] = hit[0]
                reasons[name] = f"{source} matched '{hit[1]}'"
                break
        else:
            mapping[name] = FALLBACK_CLASS
            reasons[name] = "FALLBACK: no rule matched -> other"
            fallbacks.append(name)
    return mapping, reasons, fallbacks


def write_class_map(path: Path, categories: list[dict], mapping: dict[str, int],
                    reasons: dict[str, str]) -> None:
    """Write class_map.yaml by hand so each line carries a review comment."""
    lines = [
        "# TACO category name -> LitterLens class index.",
        "# Generated once by src/prepare_data.py from the rules in PROJECT_SPEC.md section 3.",
        "# Review and edit freely; prepare_data.py loads this file if it exists",
        "# (use --rebuild-class-map to regenerate it from the rules).",
        "classes:",
        *[f"  {i}: {n}" for i, n in enumerate(CLASS_NAMES)],
        "mapping:",
    ]
    for cat in categories:
        name = cat["name"]
        idx = mapping[name]
        lines.append(f"  {json.dumps(name)}: {idx}  # {CLASS_NAMES[idx]:<7} | {reasons[name]}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def load_class_map(path: Path, categories: list[dict]) -> dict[str, int]:
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    mapping = {str(k): int(v) for k, v in cfg["mapping"].items()}
    for name, idx in mapping.items():
        if not 0 <= idx < len(CLASS_NAMES):
            raise ValueError(f"class_map.yaml: '{name}' has invalid class index {idx}")
    for cat in categories:
        if cat["name"] not in mapping:
            log.warning("Category '%s' not in class_map.yaml -> fallback to other (%d)",
                        cat["name"], FALLBACK_CLASS)
            mapping[cat["name"]] = FALLBACK_CLASS
    return mapping


# ---------------------------------------------------------------- image helpers
def exif_corrected_size(path: Path) -> tuple[int, int, int]:
    """Return (width, height, orientation) as the image is displayed (EXIF applied)."""
    with Image.open(path) as im:
        w, h = im.size
        try:
            orientation = int(im.getexif().get(EXIF_ORIENTATION_TAG, 1))
        except Exception:  # corrupt EXIF block
            orientation = 1
    if orientation in (5, 6, 7, 8):  # 90/270 degree rotations swap the axes
        w, h = h, w
    return w, h, orientation


def coco_to_yolo(bbox: list[float], img_w: int, img_h: int,
                 min_px: float) -> tuple[tuple[float, float, float, float] | None, str]:
    """COCO [x, y, w, h] in pixels -> normalised (cx, cy, w, h), clipped to the image.

    Returns (box, status) where status is "ok", "clipped", "invalid" or "tiny".
    """
    if len(bbox) != 4 or any(v != v for v in bbox):  # NaN check
        return None, "invalid"
    x, y, w, h = map(float, bbox)
    if w <= 0 or h <= 0:
        return None, "invalid"
    x1, y1 = max(0.0, x), max(0.0, y)
    x2, y2 = min(float(img_w), x + w), min(float(img_h), y + h)
    if x2 <= x1 or y2 <= y1:
        return None, "invalid"  # entirely outside the image
    status = "clipped" if (x1, y1, x2, y2) != (x, y, x + w, y + h) else "ok"
    bw, bh = x2 - x1, y2 - y1
    if bw < min_px or bh < min_px:
        return None, "tiny"
    return ((x1 + bw / 2) / img_w, (y1 + bh / 2) / img_h, bw / img_w, bh / img_h), status


def flat_name(file_name: str) -> str:
    """'batch_1/000006.jpg' -> 'batch_1_000006.jpg' (names repeat across batches)."""
    return file_name.replace("\\", "/").replace("/", "_")


# ---------------------------------------------------------------- report chart
def plot_class_distribution(dist_csv: Path, out_png: Path) -> None:
    """Single-series horizontal bars: total instances per class (split counts in the label)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with dist_csv.open(encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["class"] != "all"]
    labels = [f"{r['class']}  ({r['train']} / {r['val']} / {r['test']})" for r in rows][::-1]
    totals = [int(r["total"]) for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.barh(labels, totals, height=0.55, color="#257de0")
    for y, v in enumerate(totals):
        ax.text(v + max(totals) * 0.01, y, f"{v:,}", va="center", fontsize=9, color="#191919")
    ax.set_xlim(0, max(totals) * 1.15)
    ax.set_xlabel("Box instances (label shows train / val / test)", color="#666666")
    ax.set_title("TACO instances per LitterLens class", loc="left", fontsize=11, color="#191919")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#444444", length=0)
    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


# ---------------------------------------------------------------- main
def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Convert TACO COCO annotations to a 5-class YOLO dataset.")
    p.add_argument("--taco-dir", type=Path, default=Path("data/raw/TACO/data"),
                   help="folder holding annotations.json and the batch_* image folders")
    p.add_argument("--annotations", type=Path, default=None,
                   help="annotations file (default: <taco-dir>/annotations.json)")
    p.add_argument("--out", type=Path, default=Path("data/yolo"), help="output YOLO dataset folder")
    p.add_argument("--class-map", type=Path, default=Path("configs/class_map.yaml"))
    p.add_argument("--rebuild-class-map", action="store_true",
                   help="regenerate class_map.yaml from the rules even if it exists")
    p.add_argument("--outputs", type=Path, default=Path("outputs"), help="where reports are written")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--split", type=float, nargs=3, default=(0.70, 0.15, 0.15),
                   metavar=("TRAIN", "VAL", "TEST"))
    p.add_argument("--min-box", type=float, default=2.0, help="skip boxes narrower/shorter than this (px)")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO, format="%(levelname)s %(message)s",
        handlers=[logging.StreamHandler(),
                  logging.FileHandler(args.outputs / "prepare_data.log", mode="w", encoding="utf-8")])

    ann_path = args.annotations or args.taco_dir / "annotations.json"
    coco = json.loads(ann_path.read_text(encoding="utf-8"))
    categories = sorted(coco["categories"], key=lambda c: c["id"])
    log.info("Loaded %s: %d images, %d annotations, %d categories (ids %d..%d)",
             ann_path, len(coco["images"]), len(coco["annotations"]), len(categories),
             categories[0]["id"], categories[-1]["id"])

    # 1. category dump
    cat_txt = args.outputs / "taco_categories.txt"
    cat_txt.write_text("id\tname\tsupercategory\n" + "".join(
        f"{c['id']}\t{c['name']}\t{c['supercategory']}\n" for c in categories), encoding="utf-8")
    log.info("Wrote %s", cat_txt)

    # 2. class map
    if args.class_map.exists() and not args.rebuild_class_map:
        mapping = load_class_map(args.class_map, categories)
        log.info("Loaded existing class map %s", args.class_map)
    else:
        mapping, reasons, fallbacks = build_class_map(categories)
        write_class_map(args.class_map, categories, mapping, reasons)
        log.info("Built class map -> %s", args.class_map)
        for name in fallbacks:
            log.warning("FALLBACK to other: category '%s' matched no rule", name)
        log.info("Fallback categories: %d", len(fallbacks))
    per_class_cats = Counter(mapping[c["name"]] for c in categories)
    log.info("Categories per class: %s",
             {CLASS_NAMES[i]: per_class_cats[i] for i in range(len(CLASS_NAMES))})
    cat_id_to_cls = {c["id"]: mapping[c["name"]] for c in categories}

    # 3-4. convert, skipping missing images and bad boxes
    anns_by_img: dict[int, list[dict]] = defaultdict(list)
    for a in coco["annotations"]:
        anns_by_img[a["image_id"]].append(a)

    box_stats: Counter = Counter()
    missing, size_mismatch, rotated = [], 0, 0
    converted: dict[int, tuple[Path, list[str], Counter]] = {}
    for img in tqdm(coco["images"], desc="Converting"):
        src = args.taco_dir / img["file_name"]
        if not src.is_file():
            missing.append(img["file_name"])
            continue
        w, h, orientation = exif_corrected_size(src)
        if orientation != 1:
            rotated += 1
        if (w, h) != (img["width"], img["height"]):
            size_mismatch += 1
            log.warning("Size mismatch %s: json %dx%d, file (EXIF-corrected) %dx%d, orientation %d",
                        img["file_name"], img["width"], img["height"], w, h, orientation)
        lines, counts = [], Counter()
        for a in anns_by_img.get(img["id"], []):
            box, status = coco_to_yolo(a["bbox"], w, h, args.min_box)
            box_stats[status] += 1
            if box is None:
                log.info("Skipped %s box in %s (ann id %d): bbox=%s",
                         status, img["file_name"], a["id"], a["bbox"])
                continue
            cls = cat_id_to_cls[a["category_id"]]
            lines.append(f"{cls} {box[0]:.6f} {box[1]:.6f} {box[2]:.6f} {box[3]:.6f}")
            counts[cls] += 1
        converted[img["id"]] = (src, lines, counts)

    log.info("Images missing on disk (failed downloads): %d", len(missing))
    for f in missing:
        log.info("  missing: %s", f)
    log.info("Images with EXIF rotation: %d; size mismatches vs json: %d", rotated, size_mismatch)
    log.info("Boxes: ok=%d clipped=%d skipped_tiny=%d skipped_invalid=%d",
             box_stats["ok"], box_stats["clipped"], box_stats["tiny"], box_stats["invalid"])

    # 5. split by image
    ids = sorted(converted)
    random.seed(args.seed)
    random.shuffle(ids)
    n_train = round(len(ids) * args.split[0])
    n_val = round(len(ids) * args.split[1])
    split_ids = {"train": ids[:n_train], "val": ids[n_train:n_train + n_val],
                 "test": ids[n_train + n_val:]}

    # 6. copy images + write labels (fresh output each run)
    for sub in ("images", "labels"):
        if (args.out / sub).exists():
            shutil.rmtree(args.out / sub)
    dist: dict[str, Counter] = {}
    for split, sids in split_ids.items():
        img_dir, lbl_dir = args.out / "images" / split, args.out / "labels" / split
        img_dir.mkdir(parents=True)
        lbl_dir.mkdir(parents=True)
        dist[split] = Counter()
        for iid in tqdm(sids, desc=f"Writing {split}"):
            src, lines, counts = converted[iid]
            name = flat_name(str(src.relative_to(args.taco_dir)))
            shutil.copy2(src, img_dir / name)
            (lbl_dir / name).with_suffix(".txt").write_text(
                "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            dist[split].update(counts)
        log.info("Split %-5s: %4d images, %5d boxes", split, len(sids), sum(dist[split].values()))

    # 7. data.yaml + class distribution
    data_yaml = {
        "path": str(args.out.resolve().as_posix()),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": dict(enumerate(CLASS_NAMES)),
    }
    (args.out / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False), encoding="utf-8")
    log.info("Wrote %s", args.out / "data.yaml")

    dist_csv = args.outputs / "class_distribution.csv"
    with dist_csv.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["class_idx", "class", *SPLITS, "total"])
        for i, n in enumerate(CLASS_NAMES):
            row = [dist[s][i] for s in SPLITS]
            wr.writerow([i, n, *row, sum(row)])
        totals = [sum(dist[s].values()) for s in SPLITS]
        wr.writerow(["", "all", *totals, sum(totals)])
    log.info("Class distribution (train/val/test):")
    for i, n in enumerate(CLASS_NAMES):
        log.info("  %-8s %5d %5d %5d", n, *(dist[s][i] for s in SPLITS))
    log.info("Wrote %s", dist_csv)
    plot_class_distribution(dist_csv, args.outputs / "class_distribution.png")
    log.info("Wrote %s", args.outputs / "class_distribution.png")


if __name__ == "__main__":
    main()
