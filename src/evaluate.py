"""Evaluate every model in models/ on the TEST split and write comparison outputs.

Outputs (in --outputs, default outputs/):
  results_table.csv / results_table.md   model, mAP50, mAP50-95, P, R, CPU ms/image, size MB
  per_class_ap.csv / per_class_ap50.png  per-class AP for the best model (by test mAP50-95)
  confusion_matrix*.png, pr_curve.png     copied from the best model's Ultralytics val run
  predictions_grid.jpg                    3 good + 3 failure test predictions of the best model
"""

from __future__ import annotations

import argparse
import csv
import shutil
import time
from pathlib import Path

import cv2
import matplotlib
import numpy as np
import yaml

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from ultralytics import YOLO  # noqa: E402
from ultralytics.utils.patches import imread  # noqa: E402

IMG_EXTS = {".jpg", ".jpeg", ".png"}
# BGR colours per class (plastic, paper, metal, glass, other), shared with check_labels.py
COLORS = [(255, 128, 0), (0, 200, 255), (180, 180, 180), (60, 220, 60), (200, 0, 200)]


# ---------------------------------------------------------------- helpers
def test_images(data_yaml: Path) -> tuple[list[Path], Path, dict[int, str]]:
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    img_dir = root / cfg["test"]
    lbl_dir = root / cfg["test"].replace("images", "labels", 1)
    imgs = sorted(f for f in img_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
    return imgs, lbl_dir, {int(k): v for k, v in cfg["names"].items()}


def train_imgsz(model: YOLO, default: int = 640) -> int:
    ckpt = getattr(model, "ckpt", None) or {}
    return int((ckpt.get("train_args") or {}).get("imgsz", default))


def cpu_speed(model: YOLO, images: list[np.ndarray], imgsz: int, warmup: int = 3) -> tuple[float, float]:
    """Median CPU ms/image at batch 1: (forward pass only, preprocess+forward+postprocess).

    Median, not mean: laptop CPUs throttle and boost, so single slow frames are common."""
    for im in images[:warmup]:
        model.predict(im, imgsz=imgsz, device="cpu", verbose=False)
    infer, total = [], []
    for im in images:
        r = model.predict(im, imgsz=imgsz, device="cpu", verbose=False)[0]
        infer.append(r.speed["inference"])
        total.append(r.speed["preprocess"] + r.speed["inference"] + r.speed["postprocess"])
    return float(np.median(infer)), float(np.median(total))


def read_gt(label_path: Path, w: int, h: int) -> list[tuple[int, np.ndarray]]:
    out = []
    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                c, cx, cy, bw, bh = line.split()
                cx, cy, bw, bh = float(cx) * w, float(cy) * h, float(bw) * w, float(bh) * h
                out.append((int(c), np.array([cx - bw / 2, cy - bh / 2, cx + bw / 2, cy + bh / 2])))
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds: list[tuple[int, float, np.ndarray]], gts: list[tuple[int, np.ndarray]],
          thr: float = 0.5) -> tuple[int, int, int]:
    """Greedy class-aware matching at IoU>=thr. Returns (TP, FP, FN)."""
    used, tp = set(), 0
    for c, _, box in sorted(preds, key=lambda p: -p[1]):
        best, best_j = thr, None
        for j, (gc, gbox) in enumerate(gts):
            if j not in used and gc == c:
                v = iou(box, gbox)
                if v >= best:
                    best, best_j = v, j
        if best_j is not None:
            used.add(best_j)
            tp += 1
    return tp, len(preds) - tp, len(gts) - tp


def draw_tile(img: np.ndarray, gts, preds, names, title: str, size=(640, 480)) -> np.ndarray:
    img = img.copy()
    h, w = img.shape[:2]
    t = max(2, round(max(h, w) / 300))
    for _, box in gts:  # ground truth: white
        x1, y1, x2, y2 = box.astype(int)
        cv2.rectangle(img, (x1, y1), (x2, y2), (255, 255, 255), t)
    for c, conf, box in preds:  # predictions: class colour + label
        x1, y1, x2, y2 = box.astype(int)
        col = COLORS[c % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), col, t)
        cv2.putText(img, f"{names[c]} {conf:.2f}", (x1, max(y1 - 2 * t, 12 * t)),
                    cv2.FONT_HERSHEY_SIMPLEX, t / 2.5, col, t)
    # letterbox into the tile
    s = min(size[0] / w, size[1] / h)
    small = cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA)
    tile = np.full((size[1] + 36, size[0], 3), 30, np.uint8)
    y0, x0 = 36 + (size[1] - small.shape[0]) // 2, (size[0] - small.shape[1]) // 2
    tile[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    cv2.putText(tile, title, (8, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return tile


def per_class_chart(rows: list[dict], model_name: str, out: Path) -> None:
    """Single-series horizontal bars of AP50 per class (value at bar tip, no legend)."""
    labels = [f"{r['class']}  (n={r['instances']})" for r in rows][::-1]
    vals = [r["AP50"] for r in rows][::-1]
    fig, ax = plt.subplots(figsize=(7, 3.2), dpi=150)
    ax.barh(labels, vals, height=0.55, color="#257de0")
    for y, v in enumerate(vals):
        ax.text(v + 0.006, y, f"{v:.3f}", va="center", fontsize=9, color="#191919")
    ax.set_xlim(0, max(0.5, max(vals) * 1.2))
    ax.set_xlabel("AP@0.5 on the test split", color="#666666")
    ax.set_title(f"Per-class AP50, {model_name}", loc="left", fontsize=11, color="#191919")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color("#bbbbbb")
    ax.tick_params(colors="#444444", length=0)
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate all models in models/ on the test split.")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--data", type=Path, default=Path("data/yolo/data.yaml"))
    p.add_argument("--outputs", type=Path, default=Path("outputs"))
    p.add_argument("--project", type=Path, default=Path("runs/eval"), help="Ultralytics val run folder")
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--speed-images", type=int, default=50, help="test images used to time CPU inference")
    p.add_argument("--conf", type=float, default=0.35, help="confidence used for the predictions grid")
    p.add_argument("--min-gt", type=int, default=3, help="min GT boxes for an image to be grid-eligible")
    args = p.parse_args()
    args.outputs.mkdir(parents=True, exist_ok=True)

    weights = sorted(args.models_dir.glob("*.pt"))
    if not weights:
        raise SystemExit(f"No .pt files in {args.models_dir}")
    imgs, lbl_dir, names = test_images(args.data)
    print(f"{len(weights)} models, {len(imgs)} test images")
    speed_imgs = [imread(str(f)) for f in imgs[: args.speed_images]]

    rows, vals = [], {}
    for wpath in weights:
        name = wpath.stem
        model = YOLO(str(wpath))
        if {int(k): v for k, v in model.names.items()} != names:
            raise SystemExit(f"{wpath}: class names {model.names} differ from {args.data}")
        imgsz = train_imgsz(model)
        print(f"\n== {name} (imgsz={imgsz})")
        r = model.val(data=str(args.data.resolve()), split="test", imgsz=imgsz, batch=args.batch,
                      device="cpu", project=str(args.project.resolve()), name=name, exist_ok=True,
                      plots=True, verbose=False)
        infer_ms, total_ms = cpu_speed(model, speed_imgs, imgsz)
        rows.append(dict(model=name, imgsz=imgsz, mAP50=r.box.map50, mAP50_95=r.box.map,
                         precision=r.box.mp, recall=r.box.mr, cpu_infer_ms=infer_ms,
                         cpu_total_ms=total_ms, size_mb=wpath.stat().st_size / 1e6))
        vals[name] = (r, model, imgsz)
        print(f"   mAP50 {r.box.map50:.4f}  mAP50-95 {r.box.map:.4f}  P {r.box.mp:.4f}  "
              f"R {r.box.mr:.4f}  CPU {infer_ms:.1f} ms forward / {total_ms:.1f} ms total")

    # 1-2. comparison table
    rows.sort(key=lambda d: -d["mAP50_95"])
    cols = ["model", "imgsz", "mAP50", "mAP50_95", "precision", "recall",
            "cpu_infer_ms", "cpu_total_ms", "size_mb"]
    with (args.outputs / "results_table.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols)
        wr.writeheader()
        for d in rows:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    md = ["| Model | imgsz | mAP50 | mAP50-95 | Precision | Recall | CPU ms/img (forward) | "
          "CPU ms/img (end-to-end) | Size (MB) |",
          "|---|---|---|---|---|---|---|---|---|"]
    for d in rows:
        md.append(f"| {d['model']} | {d['imgsz']} | {d['mAP50']:.3f} | {d['mAP50_95']:.3f} | "
                  f"{d['precision']:.3f} | {d['recall']:.3f} | {d['cpu_infer_ms']:.1f} | "
                  f"{d['cpu_total_ms']:.1f} | {d['size_mb']:.1f} |")
    md.append("")
    md.append(f"Test split: {len(imgs)} images. Sorted by mAP50-95. CPU timing: batch 1, median over "
              f"{len(speed_imgs)} test images after warm-up (end-to-end = preprocess + forward + NMS). "
              "On a laptop CPU, timings vary by about 10 ms between runs, so smaller gaps are noise.")
    (args.outputs / "results_table.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n" + "\n".join(md))

    # 3. per-class AP for the best model
    best = rows[0]["model"]
    r, model, imgsz = vals[best]
    test_counts = {i: 0 for i in names}
    for f in imgs:
        for c, _ in read_gt(lbl_dir / f"{f.stem}.txt", 1, 1):
            test_counts[c] += 1
    pc = []
    for i, n in names.items():
        k = list(r.box.ap_class_index).index(i) if i in r.box.ap_class_index else None
        pc.append(dict(class_idx=i, **{"class": n}, instances=test_counts[i],
                       AP50=float(r.box.ap50[k]) if k is not None else 0.0,
                       AP50_95=float(r.box.ap[k]) if k is not None else 0.0,
                       precision=float(r.box.p[k]) if k is not None else 0.0,
                       recall=float(r.box.r[k]) if k is not None else 0.0))
    with (args.outputs / "per_class_ap.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(pc[0]))
        wr.writeheader()
        for d in pc:
            wr.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
    per_class_chart(pc, best, args.outputs / "per_class_ap50.png")
    print(f"\nBest model: {best}. Per-class AP50: " + ", ".join(f"{d['class']} {d['AP50']:.3f}" for d in pc))

    # 4. copy Ultralytics plots of the best model
    run_dir = Path(r.save_dir)
    for src, dst in (("confusion_matrix.png", "confusion_matrix.png"),
                     ("confusion_matrix_normalized.png", "confusion_matrix_normalized.png"),
                     ("BoxPR_curve.png", "pr_curve.png")):
        if (run_dir / src).exists():
            shutil.copy2(run_dir / src, args.outputs / dst)
            print(f"Copied {run_dir / src} -> {args.outputs / dst}")
        else:
            print(f"WARNING: {run_dir / src} not found")

    # 5. predictions grid: 3 good + 3 failure cases (per-image F1 at IoU 0.5, class-aware)
    scored = []
    for f in imgs:
        im = imread(str(f))
        h, w = im.shape[:2]
        gts = read_gt(lbl_dir / f"{f.stem}.txt", w, h)
        res = model.predict(im, imgsz=imgsz, conf=args.conf, device="cpu", verbose=False)[0]
        preds = [(int(c), float(s), b) for c, s, b in
                 zip(res.boxes.cls.tolist(), res.boxes.conf.tolist(), res.boxes.xyxy.cpu().numpy())]
        tp, fp, fn = match(preds, gts)
        f1 = 2 * tp / (2 * tp + fp + fn) if (tp + fp + fn) else 1.0
        scored.append(dict(file=f, gts=gts, preds=preds, tp=tp, fp=fp, fn=fn, f1=f1))
    eligible = [s for s in scored if len(s["gts"]) >= args.min_gt]
    good = sorted(eligible, key=lambda s: (-s["f1"], -s["tp"], s["file"].name))[:3]
    bad = sorted(eligible, key=lambda s: (s["f1"], -(s["fp"] + s["fn"]), s["file"].name))[:3]
    tiles = []
    for kind, group in (("GOOD", good), ("FAIL", bad)):
        for s in group:
            title = (f"{kind}  F1 {s['f1']:.2f}  TP {s['tp']} FP {s['fp']} FN {s['fn']}  "
                     f"({s['file'].stem})")
            tiles.append(draw_tile(imread(str(s["file"])), s["gts"], s["preds"], names, title))
    grid = np.vstack([np.hstack(tiles[:3]), np.hstack(tiles[3:])])
    legend = np.full((40, grid.shape[1], 3), 30, np.uint8)
    cv2.putText(legend, f"{best}, test split. White boxes = ground truth; coloured boxes = predictions "
                f"(conf >= {args.conf}). Top: best per-image F1 (IoU 0.5); bottom: worst.",
                (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    grid = np.vstack([grid, legend])
    cv2.imwrite(str(args.outputs / "predictions_grid.jpg"), grid, [cv2.IMWRITE_JPEG_QUALITY, 88])
    with (args.outputs / "predictions_grid.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(["kind", "image", "gt_boxes", "pred_boxes", "TP", "FP", "FN", "F1"])
        for kind, group in (("good", good), ("fail", bad)):
            for s in group:
                wr.writerow([kind, s["file"].name, len(s["gts"]), len(s["preds"]),
                             s["tp"], s["fp"], s["fn"], round(s["f1"], 3)])
    print(f"Predictions grid ({len(eligible)} eligible images with >= {args.min_gt} GT boxes, "
          f"conf {args.conf}): good F1 {[round(s['f1'], 2) for s in good]}, "
          f"fail F1 {[round(s['f1'], 2) for s in bad]}")
    print(f"Wrote outputs to {args.outputs}")


if __name__ == "__main__":
    t0 = time.time()
    main()
    print(f"Done in {time.time() - t0:.0f} s")
