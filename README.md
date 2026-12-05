# LitterLens

**Detect street litter in phone photos and video, sort it by material, count it, and score how clean the scene is.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics 8.4](https://img.shields.io/badge/ultralytics-8.4.227-111F68)](https://docs.ultralytics.com/)
[![Streamlit](https://img.shields.io/badge/demo-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](#5-run-the-streamlit-app)
[![Tests: pytest](https://img.shields.io/badge/tests-18%20passing-2E7D32)](tests/test_scoring.py)
[![Dataset: TACO](https://img.shields.io/badge/dataset-TACO-2E7D32)](http://tacodataset.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanakesh2006/Litter_Lens/blob/main/notebooks/train_colab.ipynb)

<p align="center">
  <img src="outputs/demo.gif" alt="LitterLens demo: boxes coloured by material, a live per-class count panel, and a cleanliness score that moves between Clean, Moderate and Dirty" width="720">
  <br>
  <sub>YOLOv8n running on held-out TACO test images, CPU only. The panel shows live per-class counts and a smoothed cleanliness score. Full 35-second video: <a href="outputs/demo.mp4"><code>outputs/demo.mp4</code></a>.</sub>
</p>

---

## Contents

- [Highlights](#highlights) · [Quick start](#quick-start)
- [Problem and motivation](#problem-and-motivation)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Cleanliness scoring](#cleanliness-scoring)
- [Video demo and app](#video-demo-and-app)
- [Limitations](#limitations)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Future work](#future-work)
- [Team and acknowledgements](#team-and-acknowledgements)

---

## Highlights

- **End-to-end pipeline:** raw TACO COCO annotations → 5-class YOLO dataset → Colab T4 training → test-split evaluation → cleanliness score → annotated video → Streamlit app.
- **Two detectors compared under identical settings:** YOLOv8n (best: test **mAP50 0.191**, mAP50-95 0.138) and YOLO26n (mAP50 0.178).
- **Runs on a laptop CPU:** about 44 ms per image for the detector, and 22.6 FPS end to end on video (detect, score, draw and encode).
- **Honest evaluation:** per-class AP, confusion matrix, automatically chosen failure cases, and a small-object analysis that explains the weakest classes.
- **Data handling done carefully:** TACO's category IDs start at 0, phone photos carry EXIF rotation, and boxes can spill past the image edge. All three are handled and visually verified.
- **Tested scoring logic:** pure, typed functions with 18 unit tests, and thresholds editable in YAML.

All seven phases of [PROJECT_SPEC.md](PROJECT_SPEC.md) are complete.

### Quick start

The trained weights are in the repo, so no dataset or GPU is needed to try it:

```bash
git clone https://github.com/kanakesh2006/Litter_Lens.git && cd Litter_Lens
pip install -r requirements.txt        # ideally inside a virtual environment
streamlit run src/app.py               # then upload a street photo or a short clip
```

---

## Problem and motivation

Campus and municipal cleaning teams usually work on fixed schedules, not where litter actually piles up. A detector that runs on ordinary phone or CCTV footage can show **where** litter is and **how much** there is, so teams can prioritise.

LitterLens fine-tunes a small, CPU-friendly object detector to find litter and sort it into five material classes. Per-image counts then feed a cleanliness score (*Clean / Moderate / Dirty*). The project is also a practical exercise in fine-tuning a modern detector on a small, difficult, real-world dataset, and in evaluating it honestly.

---

## Dataset

**TACO (Trash Annotations in Context)**: 1,500 high-resolution photos of litter in real outdoor scenes (roads, parks, beaches, woods), mostly taken on phones, with 4,784 boxes across 60 categories.

All 1,500 images were downloaded; none are missing.

### From 60 categories to 5 material classes

Sixty fine-grained categories with a few examples each are too sparse for a small model, so each TACO category is mapped to one material class. The mapping lives in [`configs/class_map.yaml`](configs/class_map.yaml) as an explicit, reviewable `category → class` dictionary. Each line records which rule produced it.

| idx | Class | Includes (examples) | Train | Val | Test | Total |
|---|---|---|---:|---:|---:|---:|
| 0 | `plastic` | bottles, bags & wrappers, film, cups, lids, straws, styrofoam, crisp packets | 1,514 | 403 | 336 | 2,253 |
| 1 | `paper` | paper, cartons, cardboard, paper cups, pizza boxes, tissues | 353 | 59 | 85 | 497 |
| 2 | `metal` | drink & food cans, aerosols, foil, bottle caps, pop tabs | 391 | 92 | 67 | 550 |
| 3 | `glass` | glass bottles, jars, cups, broken glass | 216 | 15 | 23 | 254 |
| 4 | `other` | cigarettes, food waste, shoes, rope, batteries, unlabelled litter | 741 | 254 | 235 | 1,230 |
| | **all** | | **3,215** | **823** | **746** | **4,784** |

<p align="center"><img src="outputs/class_distribution.png" alt="Bar chart of box instances per class: plastic 2,253, other 1,230, metal 550, paper 497, glass 254" width="640"></p>

The split is **by image**, 70 / 15 / 15 (1,050 / 225 / 225 images), with seed 42.

### Data pitfalls handled

| Pitfall | How it is handled |
|---|---|
| TACO category IDs start at **0** | Own COCO→YOLO converter ([`src/prepare_data.py`](src/prepare_data.py)) instead of Ultralytics' `convert_coco`, which assumes IDs start at 1 |
| Phone photos carry **EXIF rotation** (161 images) | Sizes are read with EXIF orientation applied. TACO's recorded sizes matched the displayed orientation for all 161 rotated images |
| Boxes spilling past the image edge | 7 boxes clipped; 0 boxes dropped as tiny or invalid |
| Visual verification | [`src/check_labels.py`](src/check_labels.py) draws labels using the same image loader as training, including EXIF-rotated samples ([`outputs/label_check/`](outputs/label_check/)) |

---

## Approach

```
 phone photo / video frame
            │
            ▼
 ┌──────────────────────┐   YOLOv8n (or YOLO26n), fine-tuned on TACO-5
 │  YOLO detector        │   640 px input, ~44 ms/image on a laptop CPU
 └──────────────────────┘
            │  boxes + material class + confidence (≥ 0.35)
            ▼
 ┌──────────────────────┐
 │  count per class      │   plastic · paper · metal · glass · other
 └──────────────────────┘
            │  counts + litter density (box area ÷ frame area)
            ▼
 ┌──────────────────────┐
 │  cleanliness score    │   0–100  →  Clean / Moderate / Dirty
 └──────────────────────┘   (15-frame moving average on video)
```

**Training setup.** Both models start from COCO-pretrained weights and use identical settings on a Google Colab **Tesla T4**: `epochs=50, imgsz=640, batch=16, patience=15, seed=42`, with Ultralytics' default augmentation (mosaic, HSV, flips, scaling).

| Model | Params | GFLOPs | Epochs run | Best epoch (val) | Training time |
|---|---:|---:|---:|---:|---:|
| YOLO26n | 2.4 M | 5.4 | 31 (early stop) | 16 | 10 min |
| YOLOv8n | 3.1 M | 8.6 | 50 | 35 | 14 min |

The executed notebook with all outputs is [`notebooks/trained_colab.ipynb`](notebooks/trained_colab.ipynb). Training curves, plots and logs are in [`notebooks/results/`](notebooks/results/).

---

## Results

All numbers are on the **held-out test split** (225 images, 746 boxes), produced by [`src/evaluate.py`](src/evaluate.py).

| Model | mAP50 | mAP50-95 | Precision | Recall | CPU ms / image | Size |
|---|---:|---:|---:|---:|---:|---:|
| **YOLOv8n** | **0.191** | **0.138** | 0.233 | **0.273** | 44.0 | 6.5 MB |
| YOLO26n | 0.178 | 0.125 | **0.282** | 0.266 | 44.4 | 5.4 MB |

<sub>CPU time is end-to-end (preprocess + forward + NMS) at batch size 1: the median over 50 test images on an Intel Core i7-12650H. Laptop timings vary by about 10 ms between runs, so the two models are effectively tied on speed. The Colab GPU evaluation of the same weights agrees to within 0.003 mAP ([`test_metrics_colab.csv`](notebooks/results/test_metrics_colab.csv)).</sub>

**YOLOv8n is the best model** and the default everywhere. It is slightly more accurate on both mAP metrics, while YOLO26n is about 1 MB smaller and has higher precision. YOLO26n peaked early (epoch 16) and early-stopped, while YOLOv8n kept improving until epoch 35.

TACO is a small, hard dataset (cluttered outdoor scenes, tiny objects), so absolute mAP is modest. The value of this project is a correct pipeline, honest evaluation and a working demo, not a record score.

### Per-class performance (YOLOv8n)

<p align="center"><img src="outputs/per_class_ap50.png" alt="Per-class AP50 for YOLOv8n: plastic 0.393, paper 0.233, metal 0.185, glass 0.084, other 0.061" width="640"></p>

| Class | Test instances | AP50 | AP50-95 | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| plastic | 336 | 0.393 | 0.286 | 0.285 | 0.548 |
| paper | 85 | 0.233 | 0.186 | 0.255 | 0.377 |
| metal | 67 | 0.185 | 0.138 | 0.293 | 0.239 |
| glass | 23 | 0.084 | 0.053 | 0.177 | 0.130 |
| other | 235 | 0.061 | 0.026 | 0.155 | 0.072 |

### Why the weak classes are weak: object size

At the 640 px training size, **half of all TACO boxes are smaller than 32×32 px** (COCO's definition of a "small" object), and a third are under 16×16 px:

| Class | Boxes < 32² px | Boxes < 16² px |
|---|---:|---:|
| plastic | 37% | 17% |
| paper | 21% | 7% |
| metal | 40% | 23% |
| glass | 62% | 44% |
| other | **89%** | **74%** |

The ranking of classes by AP almost exactly mirrors their share of small objects. `other` is dominated by cigarette butts, and `glass` by broken shards. Glass also has only 23 test instances, so its AP is noisy.

### Confusion matrix and PR curve

<p align="center">
  <img src="outputs/confusion_matrix_normalized.png" alt="Normalised confusion matrix for YOLOv8n on the test split" width="49%">
  <img src="outputs/pr_curve.png" alt="Precision-recall curves per class for YOLOv8n on the test split" width="49%">
</p>

The dominant error is **missed detections**, not confusion between materials. 42% of `other` and 22% of `metal` objects are never detected. When the model does detect something with the wrong material, it usually calls it `plastic`, the majority class (for example, 56% of paper and 57% of glass objects end up as plastic). That points to class imbalance.

### Good cases and failure cases

<p align="center">
  <img src="outputs/predictions_grid.jpg" alt="YOLOv8n predictions on held-out TACO test images: three good cases (top) and three failure cases (bottom)" width="100%">
</p>

The grid is chosen automatically. Each test image with at least 3 labelled objects gets a per-image F1 score at IoU 0.5 (conf ≥ 0.35), balancing correct detections against misses and false alarms. The grid shows the three best and the three worst ([`predictions_grid.csv`](outputs/predictions_grid.csv)). White boxes are ground truth; coloured boxes are predictions.

- **Good (F1 0.80–0.89):** large, isolated items with clear contrast: plastic items on sand, a red cup and a can on dry grass, a plastic cup on grass.
- **Failures (F1 0.00):** scenes with **18–37 tiny items**, such as cigarette butts scattered on pavement, gravel or sand. The model finds at most one object. These are exactly the "dirty" scenes a cleanliness score most needs to catch, which makes small-object recall the first thing to improve.

### Training curves (YOLOv8n)

<p align="center"><img src="notebooks/results/runs/yolov8n/results.png" alt="YOLOv8n training and validation losses and metrics over 50 epochs" width="100%"></p>

---

## Cleanliness scoring

Implemented in [`src/scoring.py`](src/scoring.py) as pure, typed functions with no I/O: `count_by_class`, `litter_density`, `cleanliness_score`, `score_label` and `smooth`. All weights and thresholds live in [`configs/scoring.yaml`](configs/scoring.yaml).

```
raw     = min(100, total_count × 8 + litter_density × 400)
score   = 100 − raw                                   # 100 = spotless
label   = Clean (≥ 75) · Moderate (40–74) · Dirty (< 40)
density = Σ box area ÷ frame area                      # boxes clipped to the frame, capped at 1
video   = 15-frame moving average of the score, so the label does not flicker
```

Only detections with confidence ≥ 0.35 are counted. Scores are rounded to 2 decimals, so floating-point noise cannot flip a label exactly at a threshold.

[`tests/test_scoring.py`](tests/test_scoring.py) has 18 tests covering:

- an empty frame (Clean, 100)
- heavy-litter frames (Dirty)
- borderline and exact-threshold cases
- config overrides
- confidence filtering
- clipping and capping of density
- smoothing, including that a flickering Clean/Dirty sequence settles into a steady label

**What the demo shows about the heuristic.** The rule assumes a roughly consistent camera distance. On TACO's mix of close-ups and wide shots, two failure modes appear:

- **Close-ups score as dirty.** A close-up of just 2 items (a cardboard box and a plastic panel filling the frame) scores **0 / Dirty**, because the density term dominates.
- **Missed small litter scores as clean.** A pavement scene with **37 labelled cigarette butts** scores **91 / Clean**, because the detector finds only one of them.

The score is a **heuristic** and has not been calibrated against human cleanliness ratings. It is most meaningful for footage from a fixed height, such as a walking phone video or CCTV.

---

## Video demo and app

### Annotated video

[`src/infer_video.py`](src/infer_video.py) runs the detector on every frame. It draws class-coloured boxes and overlays a panel with per-class counts, the total and the smoothed score (green, amber or red). The output is written as H.264 at the source FPS, plus a per-frame CSV.

No field footage was recorded, so the demo uses the spec's fallback: a **35-second slideshow of 24 held-out test images**, built with `--images-dir`. The `--select spread` option picks images evenly spaced from the fewest to the most labelled items, so the scenes range from clean to heavily littered. It uses ground-truth counts, never model output.

| Output | Value |
|---|---|
| [`outputs/demo.mp4`](outputs/demo.mp4) | 528 frames, 960×540, 15 FPS, H.264 (33 MB) |
| [`outputs/demo.gif`](outputs/demo.gif) | 10-second excerpt shown at the top of this page |
| [`outputs/demo_frames.csv`](outputs/demo_frames.csv) | frame, time, per-class counts, total, density, score, smoothed score, label |
| Processing speed | **22.6 FPS** on a laptop CPU, end to end |
| Label share of frames | Clean 59.8% · Moderate 30.7% · Dirty 9.5% |

### Streamlit app

[`src/app.py`](src/app.py) uses exactly the same frame logic as the video script.

- **Sidebar:** a model selector listing every `.pt` in `models/` (YOLOv8n first), a confidence slider (0.1–0.9, default 0.35), and the scoring rule.
- **Image upload (jpg/png):** the annotated image, the cleanliness label and score, item count, litter density and a per-class count table. EXIF rotation is respected.
- **Video upload (mp4, ≤ 30 s):** progress while it runs, then the annotated video, a score-over-time chart with the Clean/Dirty thresholds, summary metrics (average score, worst moment, max items, processing FPS) and downloads for the video and the per-frame CSV.

---

## Limitations

- **Small dataset.** 1,500 images, of which 1,050 are for training. Validation metrics plateau after about 15–35 epochs.
- **Small objects.** Half of all boxes are under 32×32 px at 640 px input. Cigarette butts and broken glass are largely missed.
- **Class imbalance.** Plastic makes up 47% of instances and absorbs misclassifications; glass has only 254 instances in total.
- **Outdoor conditions.** Lighting, shadows, wet surfaces and clutter (leaves, stones) cause both misses and false positives.
- **Heuristic score.** It is uncalibrated and sensitive to camera distance: close-ups inflate density, and missed small items inflate cleanliness.
- **No tracking.** In video, the same item is counted again in every frame. Counts are per frame, not unique items.
- **Non-deterministic training.** Images were cached in RAM to keep training fast on Colab. Ultralytics notes this can make results vary slightly between runs, even with a fixed seed.

---

## How to run

### 1. Set up

```bash
git clone https://github.com/kanakesh2006/Litter_Lens.git
cd Litter_Lens
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt        # CPU-only PyTorch; training runs on Colab
pytest                                 # 18 scoring tests
```

The trained weights are included in `models/` (`yolov8n.pt`, `yolo26n.pt`), so **the app and video demo work straight after setup**. The dataset is only needed to retrain or re-evaluate.

### 2. Run the Streamlit app

```bash
streamlit run src/app.py
```

Open the URL it prints (usually http://localhost:8501), then upload a photo or a short clip.

### 3. Make an annotated video

```bash
# your own footage
python src/infer_video.py --model models/yolov8n.pt --source input.mp4 --out outputs/my_video.mp4 --conf 0.35

# no footage? a slideshow from a folder of images (as used for the demo, needs the dataset)
python src/infer_video.py --images-dir data/yolo/images/test --select spread --out outputs/demo.mp4 --gif outputs/demo.gif --gif-start 10.25
```

### 4. Prepare the data (about 4.5 GB download)

```bash
git clone https://github.com/pedropro/TACO data/raw/TACO
cd data/raw/TACO && python download.py && cd ../../..   # re-run if it stops on a network error
python src/prepare_data.py      # COCO → YOLO, 5-class mapping, 70/15/15 split → data/yolo/
python src/check_labels.py      # renders boxes to outputs/label_check/ for a visual check
```

### 5. Train on Google Colab (T4)

```bash
python -m zipfile -c data/litterlens_yolo.zip data/yolo
```

1. Upload `litterlens_yolo.zip` to `MyDrive/litterlens/` in Google Drive.
2. Open [`notebooks/train_colab.ipynb`](https://colab.research.google.com/github/kanakesh2006/Litter_Lens/blob/main/notebooks/train_colab.ipynb) in Colab and select **Runtime → T4 GPU**.
3. Choose **Run all**. If the session disconnects, run it again: finished runs are skipped and interrupted ones resume.
4. Download `MyDrive/litterlens/export/models/*.pt` into `models/`.

On a machine with a GPU you can train locally instead:

```bash
python src/train.py --model yolov8n.pt --epochs 50 --imgsz 640 --name yolov8n
```

### 6. Evaluate

```bash
python src/evaluate.py          # every model in models/ on the test split → outputs/
```

Every script supports `--help`.

> **Windows note:** when writing video, OpenCV may print `Failed to load OpenH264 library`. This is harmless: OpenCV falls back to another H.264 encoder, and the output still plays in browsers.

---

## Repository structure

```
Litter_Lens/
├── PROJECT_SPEC.md              # full specification (source of truth)
├── requirements.txt             # pinned dependencies (CPU PyTorch)
├── pyproject.toml               # pytest configuration
├── configs/
│   ├── class_map.yaml           # TACO category → 5-class mapping (reviewable)
│   └── scoring.yaml             # cleanliness score weights and thresholds
├── src/
│   ├── prepare_data.py          # COCO → YOLO conversion, class merging, split
│   ├── check_labels.py          # draws labels on samples for a visual check
│   ├── train.py                 # training CLI (same settings as the notebook)
│   ├── evaluate.py              # test-split evaluation and all result artefacts
│   ├── scoring.py               # cleanliness score (pure functions)
│   ├── infer_video.py           # annotated video + per-frame CSV (+ slideshow, GIF)
│   └── app.py                   # Streamlit demo
├── tests/
│   └── test_scoring.py          # 18 unit tests
├── notebooks/
│   ├── train_colab.ipynb        # Colab training notebook (clean)
│   ├── trained_colab.ipynb      # the same notebook, executed, with outputs
│   └── results/                 # Colab run folders, logs, test metrics, exported plots
├── models/
│   ├── yolov8n.pt               # best model (test mAP50 0.191)
│   └── yolo26n.pt
├── outputs/                     # results tables, charts, demo video/GIF, label checks
└── runs/eval/                   # Ultralytics test-split validation runs (CPU)
```

---

## Future work

- **More data**, especially close-ups of small litter, by combining TACO with other litter datasets.
- **Higher input resolution or tiled inference** (for example, `imgsz=960`) to recover cigarette butts and glass shards.
- **Object tracking** in video (for example, ByteTrack) to count unique items rather than per-frame detections.
- **GPS-tagged litter maps** that aggregate detections into a cleanliness heat-map for a campus or district.
- **Calibrating the cleanliness score** against human ratings, and normalising density by camera height.

---

## Team and acknowledgements

**Team:** Kanakesh Kapaganti

- **Dataset:** TACO by Pedro F. Proença and Pedro Simões. See the [TACO repository](https://github.com/pedropro/TACO) for licence details.
- **Detector framework:** [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8, YOLO26).
- **Demo app:** [Streamlit](https://streamlit.io/).
- **Training compute:** Google Colab.

### Citation

```bibtex
@article{proenca2020taco,
  title   = {TACO: Trash Annotations in Context for Litter Detection},
  author  = {Proen{\c{c}}a, Pedro F. and Sim{\~o}es, Pedro},
  journal = {arXiv preprint arXiv:2003.06975},
  year    = {2020}
}
```
