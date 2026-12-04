"""Unit tests for src/scoring.py (run: pytest)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from scoring import (  # noqa: E402
    DEFAULT_CFG,
    Detection,
    cleanliness_score,
    count_by_class,
    litter_density,
    score_label,
    smooth,
)


def det(cls_name="plastic", conf=0.9, box=(0, 0, 10, 10)):
    return Detection(cls_name, conf, *box)


# ---------------------------------------------------------------- empty frame
def test_empty_frame_is_clean_100():
    counts = count_by_class([], conf_thresh=0.35)
    assert counts == {"plastic": 0, "paper": 0, "metal": 0, "glass": 0, "other": 0}
    density = litter_density([], 640, 480)
    assert density == 0.0
    assert cleanliness_score(sum(counts.values()), density) == ("Clean", 100.0)


# ---------------------------------------------------------------- heavy litter
def test_heavy_litter_is_dirty():
    dets = [det(c, 0.8, (i * 20, 0, i * 20 + 15, 15))
            for i, c in enumerate(["plastic", "paper", "metal", "other", "glass"] * 3)]
    label, score = cleanliness_score(len(dets), litter_density(dets, 640, 480))
    assert label == "Dirty"
    assert score == 0.0  # 15 items * 8 = 120 -> raw capped at 100


def test_large_area_alone_is_dirty():
    one_big = [det(box=(0, 0, 640, 300))]  # ~62% of the frame
    label, score = cleanliness_score(1, litter_density(one_big, 640, 480))
    assert label == "Dirty" and score == 0.0


# ---------------------------------------------------------------- borderline cases
@pytest.mark.parametrize("count, density, expected", [
    (3, 0.0, ("Clean", 76.0)),        # raw 24
    (0, 0.0625, ("Clean", 75.0)),     # raw 25 -> exactly on the Clean threshold
    (4, 0.0, ("Moderate", 68.0)),     # raw 32
    (5, 0.05, ("Moderate", 40.0)),    # raw 60 (float noise rounded away) -> exactly Moderate
    (5, 0.0525, ("Dirty", 39.0)),     # raw 61 -> just below Moderate
])
def test_borderline(count, density, expected):
    assert cleanliness_score(count, density) == expected


def test_threshold_edges():
    assert score_label(75.0) == "Clean"
    assert score_label(74.99) == "Moderate"
    assert score_label(40.0) == "Moderate"
    assert score_label(39.99) == "Dirty"


def test_config_is_respected():
    cfg = {**DEFAULT_CFG, "count_weight": 20.0}
    assert cleanliness_score(2, 0.0, cfg) == ("Moderate", 60.0)


def test_negative_inputs_rejected():
    with pytest.raises(ValueError):
        cleanliness_score(-1, 0.0)


# ---------------------------------------------------------------- counting and density
def test_count_respects_conf_threshold():
    dets = [det("plastic", 0.9), det("plastic", 0.2), det("glass", 0.35), det("metal", 0.34)]
    counts = count_by_class(dets, conf_thresh=0.35)
    assert counts["plastic"] == 1 and counts["glass"] == 1 and counts["metal"] == 0


def test_density_clips_boxes_to_frame_and_caps():
    half_outside = [det(box=(-50, 0, 50, 100))]  # only 50x100 inside a 100x100 frame
    assert litter_density(half_outside, 100, 100) == pytest.approx(0.5)
    overlapping = [det(box=(0, 0, 100, 100))] * 3  # summed areas > frame -> capped
    assert litter_density(overlapping, 100, 100) == 1.0


def test_density_rejects_bad_frame():
    with pytest.raises(ValueError):
        litter_density([], 0, 100)


# ---------------------------------------------------------------- smoothing
def test_smooth_uses_last_window_only():
    assert smooth([0.0] * 10 + [100.0] * 15, window=15) == 100.0


def test_smooth_partial_window_at_start():
    assert smooth([100.0, 50.0], window=15) == 75.0


def test_smooth_damps_flicker():
    flicker = [100.0, 30.0] * 10  # label would flip Clean <-> Dirty every frame
    smoothed = [smooth(flicker[: i + 1], window=15) for i in range(len(flicker))]
    labels = {score_label(s) for s in smoothed[14:]}
    assert labels == {"Moderate"}  # steady once the window is full


def test_smooth_rejects_empty():
    with pytest.raises(ValueError):
        smooth([])
