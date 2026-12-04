"""Cleanliness scoring: pure, typed functions with no I/O.

A frame's detections are counted per class, turned into a litter density
(box area / frame area) and combined into a 0-100 cleanliness score, where
100 means spotless. Thresholds come from configs/scoring.yaml (loaded by the caller).
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

CLASS_NAMES: tuple[str, ...] = ("plastic", "paper", "metal", "glass", "other")

DEFAULT_CFG: dict[str, float] = {
    "count_weight": 8.0,
    "density_weight": 400.0,
    "max_raw": 100.0,
    "clean_min": 75.0,
    "moderate_min": 40.0,
}

LABEL_CLEAN, LABEL_MODERATE, LABEL_DIRTY = "Clean", "Moderate", "Dirty"


@dataclass(frozen=True)
class Detection:
    """One detected object: class name, confidence and pixel box (x1, y1, x2, y2)."""

    cls_name: str
    conf: float
    x1: float
    y1: float
    x2: float
    y2: float


def filter_by_conf(detections: Iterable[Detection], conf_thresh: float) -> list[Detection]:
    """Keep detections with confidence >= conf_thresh."""
    return [d for d in detections if d.conf >= conf_thresh]


def count_by_class(detections: Iterable[Detection], conf_thresh: float,
                   class_names: Sequence[str] = CLASS_NAMES) -> dict[str, int]:
    """Count detections per class at or above conf_thresh.

    Every name in class_names is present (0 if absent). Unknown class names are
    counted under their own key so nothing is silently dropped.
    """
    counts = {name: 0 for name in class_names}
    for d in filter_by_conf(detections, conf_thresh):
        counts[d.cls_name] = counts.get(d.cls_name, 0) + 1
    return counts


def litter_density(detections: Iterable[Detection], frame_w: int, frame_h: int) -> float:
    """Total box area / frame area, with boxes clipped to the frame; capped at 1.0.

    Overlapping boxes are summed (not unioned), which is why the result is capped.
    The caller filters by confidence first (see filter_by_conf).
    """
    if frame_w <= 0 or frame_h <= 0:
        raise ValueError(f"frame size must be positive, got {frame_w}x{frame_h}")
    area = 0.0
    for d in detections:
        w = min(d.x2, frame_w) - max(d.x1, 0.0)
        h = min(d.y2, frame_h) - max(d.y1, 0.0)
        if w > 0 and h > 0:
            area += w * h
    return min(1.0, area / (frame_w * frame_h))


def score_label(score: float, cfg: Mapping[str, float] = DEFAULT_CFG) -> str:
    """Clean if score >= clean_min, Moderate if score >= moderate_min, else Dirty."""
    if score >= cfg["clean_min"]:
        return LABEL_CLEAN
    if score >= cfg["moderate_min"]:
        return LABEL_MODERATE
    return LABEL_DIRTY


def cleanliness_score(total_count: int, density: float,
                      cfg: Mapping[str, float] = DEFAULT_CFG) -> tuple[str, float]:
    """Return (label, score) with score in [0, 100]; 100 = spotless.

    raw = min(max_raw, total_count * count_weight + density * density_weight)
    score = 100 - raw, rounded to 2 decimals so float noise cannot flip a label
    at an exact threshold.
    """
    if total_count < 0 or density < 0:
        raise ValueError("total_count and density must be non-negative")
    raw = min(cfg["max_raw"], total_count * cfg["count_weight"] + density * cfg["density_weight"])
    score = round(max(0.0, 100.0 - raw), 2)
    return score_label(score, cfg), score


def smooth(scores: Sequence[float], window: int = 15) -> float:
    """Moving average of the last `window` scores (fewer at the start of a video)."""
    if not scores:
        raise ValueError("smooth() needs at least one score")
    if window < 1:
        raise ValueError("window must be >= 1")
    tail = scores[-window:]
    return sum(tail) / len(tail)
