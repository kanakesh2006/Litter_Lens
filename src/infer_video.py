"""Annotated litter-detection video with live per-class counts and a cleanliness score.

Video file:
    python src/infer_video.py --model models/yolov8n.pt --source input.mp4 --out outputs/demo.mp4 --conf 0.35
No footage? Build a slideshow from images (e.g. the test split):
    python src/infer_video.py --images-dir data/yolo/images/test --out outputs/demo.mp4 --gif outputs/demo.gif

Writes the annotated video (H.264 when available, at the source FPS), a per-frame CSV
(frame, counts per class, score) and prints the average processing FPS.
The frame logic here (FrameScorer, annotate) is shared with the Streamlit app.
"""

from __future__ import annotations

import argparse
import csv
import random
import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np
import yaml
from ultralytics import YOLO
from ultralytics.utils.patches import imread

from scoring import (
    CLASS_NAMES, DEFAULT_CFG, LABEL_CLEAN, LABEL_MODERATE, Detection,
    cleanliness_score, count_by_class, filter_by_conf, litter_density, score_label, smooth,
)

IMG_EXTS = {".jpg", ".jpeg", ".png"}
# BGR colours per class (same as check_labels.py / evaluate.py)
CLASS_COLORS = {"plastic": (255, 128, 0), "paper": (0, 200, 255), "metal": (180, 180, 180),
                "glass": (60, 220, 60), "other": (200, 0, 200)}
LABEL_COLORS = {LABEL_CLEAN: (80, 175, 76), LABEL_MODERATE: (0, 170, 255), "Dirty": (60, 60, 230)}


# ---------------------------------------------------------------- config / detection
def load_scoring_cfg(path: Path) -> dict:
    cfg = dict(DEFAULT_CFG, conf_thresh=0.35, smooth_window=15)
    if path.exists():
        cfg.update({k: float(v) for k, v in (yaml.safe_load(path.read_text(encoding="utf-8")) or {}).items()})
    return cfg


def model_imgsz(model: YOLO, default: int = 640) -> int:
    ckpt = getattr(model, "ckpt", None) or {}
    return int((ckpt.get("train_args") or {}).get("imgsz", default))


def detect(model: YOLO, frame: np.ndarray, conf: float, imgsz: int) -> list[Detection]:
    """Run the detector on one BGR frame and return Detection objects."""
    r = model.predict(frame, conf=conf, imgsz=imgsz, device="cpu", verbose=False)[0]
    names = r.names
    return [Detection(names[int(c)], float(s), *map(float, b))
            for c, s, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]


# ---------------------------------------------------------------- per-frame scoring
@dataclass
class FrameResult:
    counts: dict[str, int]
    total: int
    density: float
    score: float           # this frame
    smoothed: float        # moving average over the window
    label: str             # label of the smoothed score
    detections: list[Detection]


@dataclass
class FrameScorer:
    """Keeps the score history of a video so the label can be smoothed."""

    cfg: dict
    history: list[float] = field(default_factory=list)

    def step(self, detections: list[Detection], frame_w: int, frame_h: int) -> FrameResult:
        kept = filter_by_conf(detections, self.cfg["conf_thresh"])
        counts = count_by_class(kept, self.cfg["conf_thresh"])
        total = sum(counts.values())
        density = litter_density(kept, frame_w, frame_h)
        _, score = cleanliness_score(total, density, self.cfg)
        self.history.append(score)
        smoothed = smooth(self.history, int(self.cfg["smooth_window"]))
        return FrameResult(counts, total, density, score, smoothed,
                           score_label(smoothed, self.cfg), kept)


# ---------------------------------------------------------------- drawing
def draw_detections(frame: np.ndarray, detections: list[Detection]) -> np.ndarray:
    h = frame.shape[0]
    t = max(2, round(h / 360))
    fs = max(0.45, h / 1400)
    for d in detections:
        col = CLASS_COLORS.get(d.cls_name, (255, 255, 255))
        p1, p2 = (int(d.x1), int(d.y1)), (int(d.x2), int(d.y2))
        cv2.rectangle(frame, p1, p2, col, t)
        text = f"{d.cls_name} {d.conf:.2f}"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        y = max(p1[1], th + 6)
        cv2.rectangle(frame, (p1[0], y - th - 6), (p1[0] + tw + 6, y), col, -1)
        cv2.putText(frame, text, (p1[0] + 3, y - 4), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20), 1,
                    cv2.LINE_AA)
    return frame


def draw_panel(frame: np.ndarray, res: FrameResult) -> np.ndarray:
    """Top-left panel: per-class counts, total and the smoothed score with a coloured label."""
    h = frame.shape[0]
    s = h / 720  # scale everything to frame height
    pad, line = int(14 * s), int(28 * s)
    fs, th = 0.62 * s, max(1, round(1.4 * s))
    pw, ph = int(250 * s), pad * 2 + line * (len(CLASS_NAMES) + 4)
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (pw, ph), (25, 25, 25), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)
    x, y = pad, pad + int(20 * s)
    cv2.putText(frame, "LitterLens", (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs * 1.1, (255, 255, 255), th + 1,
                cv2.LINE_AA)
    y += line
    for name in CLASS_NAMES:
        cv2.rectangle(frame, (x, y - int(13 * s)), (x + int(14 * s), y + int(1 * s)), CLASS_COLORS[name], -1)
        cv2.putText(frame, name, (x + int(24 * s), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (230, 230, 230), th,
                    cv2.LINE_AA)
        cv2.putText(frame, str(res.counts.get(name, 0)), (pw - pad - int(30 * s), y),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th, cv2.LINE_AA)
        y += line
    cv2.line(frame, (x, y - int(18 * s)), (pw - pad, y - int(18 * s)), (110, 110, 110), 1)
    cv2.putText(frame, "total", (x + int(24 * s), y), cv2.FONT_HERSHEY_SIMPLEX, fs, (230, 230, 230), th,
                cv2.LINE_AA)
    cv2.putText(frame, str(res.total), (pw - pad - int(30 * s), y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), th + 1, cv2.LINE_AA)
    y += line + int(6 * s)
    cv2.putText(frame, f"score {res.smoothed:.0f}/100", (x, y), cv2.FONT_HERSHEY_SIMPLEX, fs,
                (255, 255, 255), th, cv2.LINE_AA)
    y += int(10 * s)
    col = LABEL_COLORS[res.label]
    cv2.rectangle(frame, (x, y), (pw - pad, y + int(30 * s)), col, -1)
    (tw, _), _ = cv2.getTextSize(res.label.upper(), cv2.FONT_HERSHEY_SIMPLEX, fs, th + 1)
    cv2.putText(frame, res.label.upper(), (x + ((pw - pad - x) - tw) // 2, y + int(22 * s)),
                cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th + 1, cv2.LINE_AA)
    return frame


def annotate(frame: np.ndarray, res: FrameResult) -> np.ndarray:
    return draw_panel(draw_detections(frame, res.detections), res)


# ---------------------------------------------------------------- frame sources
def video_frames(source: Path) -> tuple[Iterator[tuple[np.ndarray, str]], float, int]:
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video {source}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    def gen():
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame, ""
        cap.release()
    return gen(), fps, n


def letterbox(img: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    s = min(w / img.shape[1], h / img.shape[0])
    small = cv2.resize(img, (round(img.shape[1] * s), round(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((h, w, 3), np.uint8)
    y0, x0 = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y0:y0 + small.shape[0], x0:x0 + small.shape[1]] = small
    return canvas


def label_count(img: Path) -> int:
    """Number of ground-truth boxes for a YOLO-layout image (.../images/x/f.jpg -> .../labels/x/f.txt)."""
    parts = list(img.parts)
    if "images" not in parts:
        return 0
    i = len(parts) - 1 - parts[::-1].index("images")
    lbl = Path(*parts[:i], "labels", *parts[i + 1:]).with_suffix(".txt")
    return sum(1 for ln in lbl.read_text(encoding="utf-8").splitlines() if ln.strip()) if lbl.exists() else 0


def select_images(imgs: list[Path], n: int, mode: str, seed: int) -> list[Path]:
    """random: seeded sample. spread: n images evenly spaced over the ground-truth box-count
    ranking, ordered from fewest to most labelled items (so a demo walks clean -> dirty)."""
    n = min(n, len(imgs))
    if mode == "spread":
        ranked = sorted(imgs, key=lambda f: (label_count(f), f.name))
        idx = np.linspace(0, len(ranked) - 1, n).round().astype(int)
        return [ranked[i] for i in idx]
    random.seed(seed)
    return random.sample(imgs, n)


def slideshow_frames(images_dir: Path, size: tuple[int, int], fps: float, seconds_per_image: float,
                     max_images: int, seed: int, select: str = "random",
                     ) -> tuple[Iterator[tuple[np.ndarray, str]], float, int, list[Path]]:
    """Each image is letterboxed to `size` and held for seconds_per_image (EXIF-aware read)."""
    imgs = sorted(f for f in images_dir.iterdir() if f.suffix.lower() in IMG_EXTS)
    if not imgs:
        raise SystemExit(f"No images in {images_dir}")
    picked = select_images(imgs, max_images, select, seed)
    per = max(1, round(fps * seconds_per_image))

    def gen():
        for f in picked:
            frame = letterbox(imread(str(f)), size)
            for _ in range(per):
                yield frame.copy(), f.name
    return gen(), fps, per * len(picked), picked


# ---------------------------------------------------------------- writing
def open_writer(path: Path, fps: float, size: tuple[int, int]) -> tuple[cv2.VideoWriter, str]:
    """H.264 (browser-playable) if this OpenCV build supports it, else MPEG-4 Part 2."""
    path.parent.mkdir(parents=True, exist_ok=True)
    for fourcc in ("avc1", "mp4v"):
        w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
        if w.isOpened():
            return w, fourcc
    raise SystemExit(f"Could not open a video writer for {path}")


def process(model: YOLO, frames: Iterator[tuple[np.ndarray, str]], fps: float, out: Path, cfg: dict,
            total_frames: int = 0, progress=None) -> tuple[list[dict], float, str]:
    """Detect, score and annotate every frame; write the video. Returns (rows, processing fps, codec)."""
    imgsz = model_imgsz(model)
    scorer = FrameScorer(cfg)
    writer, codec, rows = None, "", []
    t0 = time.perf_counter()
    for i, (frame, src) in enumerate(frames):
        if writer is None:
            writer, codec = open_writer(out, fps, (frame.shape[1], frame.shape[0]))
        res = scorer.step(detect(model, frame, cfg["conf_thresh"], imgsz), frame.shape[1], frame.shape[0])
        writer.write(annotate(frame, res))
        rows.append({"frame": i, "time_s": round(i / fps, 3), "source": src,
                     **{c: res.counts.get(c, 0) for c in CLASS_NAMES}, "total": res.total,
                     "density": round(res.density, 5), "score": res.score,
                     "score_smoothed": round(res.smoothed, 2), "label": res.label})
        if progress:
            progress(i + 1, total_frames)
    if writer is not None:
        writer.release()
    elapsed = time.perf_counter() - t0
    return rows, (len(rows) / elapsed if elapsed > 0 else 0.0), codec


def write_rows_csv(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def make_gif(video: Path, gif: Path, seconds: float = 10.0, width: int = 480, gif_fps: float = 8.0,
             start_s: float = 0.0) -> int:
    """Short GIF from a video (Pillow), sampled at gif_fps. Returns the number of frames."""
    from PIL import Image
    cap = cv2.VideoCapture(str(video))
    vfps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    step = max(1, round(vfps / gif_fps))
    first, last = round(start_s * vfps), round((start_s + seconds) * vfps)
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok or i >= last:
            break
        if i >= first and (i - first) % step == 0:
            h = round(frame.shape[0] * width / frame.shape[1])
            rgb = cv2.cvtColor(cv2.resize(frame, (width, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb).quantize(colors=128, dither=Image.Dither.NONE))
        i += 1
    cap.release()
    if not frames:
        raise SystemExit(f"No frames read from {video}")
    gif.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(gif, save_all=True, append_images=frames[1:], duration=round(1000 * step / vfps),
                   loop=0, optimize=True)
    return len(frames)


# ---------------------------------------------------------------- main
def main() -> None:
    p = argparse.ArgumentParser(description="Annotated litter video with live counts and cleanliness score.")
    p.add_argument("--model", type=Path, default=Path("models/yolov8n.pt"))
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--source", type=Path, help="input video file")
    src.add_argument("--images-dir", type=Path, help="build a slideshow from the images in this folder")
    p.add_argument("--out", type=Path, default=Path("outputs/demo.mp4"))
    p.add_argument("--frames-csv", type=Path, default=Path("outputs/demo_frames.csv"))
    p.add_argument("--conf", type=float, default=None, help="confidence threshold (default: scoring.yaml)")
    p.add_argument("--scoring", type=Path, default=Path("configs/scoring.yaml"))
    p.add_argument("--window", type=int, default=None, help="smoothing window in frames (default: scoring.yaml)")
    # slideshow options
    p.add_argument("--fps", type=float, default=15.0, help="slideshow FPS")
    p.add_argument("--seconds-per-image", type=float, default=1.5)
    p.add_argument("--max-images", type=int, default=24)
    p.add_argument("--size", type=int, nargs=2, default=(960, 540), metavar=("W", "H"), help="slideshow frame size")
    p.add_argument("--select", choices=["random", "spread"], default="random",
                   help="slideshow image choice: seeded random sample, or an even spread over the "
                        "ground-truth item count (fewest -> most; needs a YOLO labels/ folder)")
    p.add_argument("--seed", type=int, default=42)
    # GIF
    p.add_argument("--gif", type=Path, default=None, help="also write a short GIF of the output (e.g. outputs/demo.gif)")
    p.add_argument("--gif-seconds", type=float, default=10.0)
    p.add_argument("--gif-start", type=float, default=0.0, help="GIF start time in seconds")
    args = p.parse_args()

    cfg = load_scoring_cfg(args.scoring)
    if args.conf is not None:
        cfg["conf_thresh"] = args.conf
    if args.window is not None:
        cfg["smooth_window"] = args.window
    model = YOLO(str(args.model))

    if args.source:
        frames, fps, n = video_frames(args.source)
        print(f"Video {args.source}: {n} frames at {fps:.2f} FPS")
    else:
        frames, fps, n, picked = slideshow_frames(args.images_dir, tuple(args.size), args.fps,
                                                  args.seconds_per_image, args.max_images, args.seed,
                                                  args.select)
        print(f"Slideshow ({args.select}): {len(picked)} images from {args.images_dir}, "
              f"GT items per image {[label_count(f) for f in picked]}")
        print(f"  {args.seconds_per_image}s each, "
              f"{n} frames at {fps:.0f} FPS ({n / fps:.0f} s)")
    print(f"Model {args.model}, conf {cfg['conf_thresh']}, smoothing window {int(cfg['smooth_window'])} frames")

    def progress(i, total):
        if i % 100 == 0 or i == total:
            print(f"  {i}/{total or '?'} frames")

    rows, proc_fps, codec = process(model, frames, fps, args.out, cfg, n, progress)
    write_rows_csv(rows, args.frames_csv)
    labels = {lab: sum(r["label"] == lab for r in rows) for lab in LABEL_COLORS}
    print(f"Wrote {args.out} ({len(rows)} frames, codec {codec}, {args.out.stat().st_size / 1e6:.1f} MB)")
    print(f"Wrote {args.frames_csv}")
    print(f"Average processing FPS: {proc_fps:.1f}  (detector + scoring + drawing + encoding, CPU)")
    print(f"Mean items/frame {np.mean([r['total'] for r in rows]):.2f}, "
          f"mean smoothed score {np.mean([r['score_smoothed'] for r in rows]):.1f}, label frames {labels}")
    if args.gif:
        k = make_gif(args.out, args.gif, args.gif_seconds, start_s=args.gif_start)
        print(f"Wrote {args.gif} ({k} frames, {args.gif.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
