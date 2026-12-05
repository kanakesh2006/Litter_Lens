"""LitterLens Streamlit demo: upload an image or a short video -> detections, counts, cleanliness score.

Run from the repository root:
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from infer_video import (  # noqa: E402
    FrameScorer, annotate, detect, load_scoring_cfg, model_imgsz, process, video_frames,
)
from scoring import CLASS_NAMES  # noqa: E402

MODELS_DIR = ROOT / "models"
SCORING_CFG = ROOT / "configs" / "scoring.yaml"
MAX_VIDEO_S = 30.0
LABEL_EMOJI = {"Clean": "🟢", "Moderate": "🟠", "Dirty": "🔴"}


# ---------------------------------------------------------------- processing (no Streamlit calls)
def list_models(models_dir: Path = MODELS_DIR) -> list[Path]:
    """All .pt files, best model (yolov8n) first if present."""
    models = sorted(models_dir.glob("*.pt"))
    return sorted(models, key=lambda p: (p.stem != "yolov8n", p.stem))


def analyze_image(model, bgr: np.ndarray, cfg: dict) -> dict:
    """Detect + score one image. Returns annotated RGB image, counts, score and label."""
    res = FrameScorer(cfg).step(detect(model, bgr, cfg["conf_thresh"], model_imgsz(model)),
                                bgr.shape[1], bgr.shape[0])
    annotated = annotate(bgr.copy(), res)
    return {"image_rgb": cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB), "counts": res.counts,
            "total": res.total, "density": res.density, "score": res.score, "label": res.label}


def video_duration(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    cap.release()
    return n / fps if n > 0 else 0.0


def analyze_video(model, src: Path, out: Path, cfg: dict, progress=None) -> tuple[pd.DataFrame, float]:
    """Same pipeline as infer_video.py. Returns (per-frame DataFrame, processing FPS)."""
    frames, fps, n = video_frames(src)
    rows, proc_fps, _ = process(model, frames, fps, out, cfg, n, progress)
    return pd.DataFrame(rows), proc_fps


def read_image(data: bytes) -> np.ndarray:
    """Uploaded bytes -> BGR array with EXIF orientation applied (phone photos)."""
    from io import BytesIO

    from PIL import Image, ImageOps
    with Image.open(BytesIO(data)) as im:
        rgb = np.array(ImageOps.exif_transpose(im).convert("RGB"))
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------- UI
def counts_table(counts: dict[str, int]) -> pd.DataFrame:
    return pd.DataFrame({"class": list(CLASS_NAMES), "count": [counts.get(c, 0) for c in CLASS_NAMES]})


def score_chart(df: pd.DataFrame, cfg: dict):
    """Smoothed score over time with the Clean / Dirty thresholds as reference lines."""
    import altair as alt
    base = alt.Chart(df).encode(x=alt.X("time_s:Q", title="time (s)"))
    line = base.mark_line(color="#257de0", strokeWidth=2).encode(
        y=alt.Y("score_smoothed:Q", title="cleanliness score (smoothed)", scale=alt.Scale(domain=[0, 100])),
        tooltip=[alt.Tooltip("time_s:Q", title="time (s)", format=".1f"),
                 alt.Tooltip("score_smoothed:Q", title="score", format=".0f"),
                 alt.Tooltip("label:N", title="label"), alt.Tooltip("total:Q", title="items")])
    rules = pd.DataFrame({"y": [cfg["clean_min"], cfg["moderate_min"]],
                          "text": [f"Clean ≥ {cfg['clean_min']:.0f}", f"Dirty < {cfg['moderate_min']:.0f}"]})
    rule = alt.Chart(rules).mark_rule(color="#999999", strokeDash=[4, 4]).encode(y="y:Q")
    text = alt.Chart(rules).mark_text(align="left", dx=4, dy=-6, color="#666666", fontSize=11).encode(
        y="y:Q", x=alt.value(0), text="text:N")
    return (line + rule + text).properties(height=260)


def main() -> None:
    import streamlit as st
    from ultralytics import YOLO

    st.set_page_config(page_title="LitterLens", page_icon="🗑️", layout="wide")

    @st.cache_resource(show_spinner="Loading model...")
    def load_model(path: str, mtime: float):
        return YOLO(path)

    cfg = load_scoring_cfg(SCORING_CFG)
    models = list_models()

    with st.sidebar:
        st.header("Settings")
        if not models:
            st.error(f"No .pt files in {MODELS_DIR}. Copy a trained best.pt there.")
            st.stop()
        model_path = st.selectbox("Model", models, format_func=lambda p: p.name)
        conf = st.slider("Confidence threshold", 0.1, 0.9, float(cfg["conf_thresh"]), 0.05,
                         help="Detections below this confidence are hidden and not counted.")
        cfg["conf_thresh"] = conf
        st.divider()
        st.markdown(
            "**Cleanliness score** (0–100, 100 = spotless)\n\n"
            f"`raw = min(100, items × {cfg['count_weight']:.0f} + density × {cfg['density_weight']:.0f})`  \n"
            "`score = 100 − raw`\n\n"
            f"Clean ≥ {cfg['clean_min']:.0f} · Moderate ≥ {cfg['moderate_min']:.0f} · Dirty below.  \n"
            "Density = box area ÷ frame area. Heuristic, not calibrated against human ratings.")

    model = load_model(str(model_path), model_path.stat().st_mtime)

    st.title("LitterLens")
    st.caption("Detect street litter, sort it by material and score how clean the scene is. "
               "YOLO fine-tuned on the TACO dataset · runs on CPU.")

    up = st.file_uploader("Upload an image (jpg/png) or a short video (mp4, up to 30 s)",
                          type=["jpg", "jpeg", "png", "mp4"])
    if up is None:
        st.info("Upload a photo or a short clip of a street, campus path or park to get started.")
        return

    if up.name.lower().endswith(".mp4"):
        with tempfile.TemporaryDirectory() as tmp:
            src, out = Path(tmp) / "input.mp4", Path(tmp) / "annotated.mp4"
            src.write_bytes(up.getvalue())
            dur = video_duration(src)
            if dur <= 0:
                st.error("Could not read this video.")
                return
            if dur > MAX_VIDEO_S:
                st.error(f"Video is {dur:.0f} s long; please upload a clip of {MAX_VIDEO_S:.0f} s or less.")
                return
            bar = st.progress(0.0, text="Processing video...")

            def progress(i, total):
                if total:
                    bar.progress(min(1.0, i / total), text=f"Processing frame {i}/{total}")

            df, proc_fps = analyze_video(model, src, out, cfg, progress)
            bar.empty()
            video_bytes = out.read_bytes()

        worst = df.loc[df["score_smoothed"].idxmin()]
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Average score", f"{df['score_smoothed'].mean():.0f} / 100")
        c2.metric("Worst moment", f"{LABEL_EMOJI[worst['label']]} {worst['label']}",
                  f"{worst['score_smoothed']:.0f} at {worst['time_s']:.1f} s", delta_color="off")
        c3.metric("Max items in a frame", int(df["total"].max()))
        c4.metric("Processing speed", f"{proc_fps:.1f} FPS")
        left, right = st.columns([3, 2])
        with left:
            st.video(video_bytes)
        with right:
            st.subheader("Score over time")
            st.altair_chart(score_chart(df, cfg), width="stretch")
            st.subheader("Items detected (max per frame)")
            st.dataframe(counts_table({c: int(df[c].max()) for c in CLASS_NAMES}),
                         hide_index=True, width="stretch")
        d1, d2 = st.columns(2)
        d1.download_button("Download annotated video", video_bytes, "litterlens_annotated.mp4", "video/mp4")
        d2.download_button("Download per-frame CSV", df.to_csv(index=False), "litterlens_frames.csv", "text/csv")
    else:
        r = analyze_image(model, read_image(up.getvalue()), cfg)
        left, right = st.columns([3, 2])
        with left:
            st.image(r["image_rgb"], width="stretch")
        with right:
            st.metric("Cleanliness", f"{LABEL_EMOJI[r['label']]} {r['label']}", f"score {r['score']:.0f} / 100",
                      delta_color="off")
            st.metric("Litter items", r["total"])
            st.metric("Litter density", f"{r['density']:.1%}", help="Total box area ÷ image area")
            st.dataframe(counts_table(r["counts"]), hide_index=True, width="stretch")


if __name__ == "__main__":
    main()
