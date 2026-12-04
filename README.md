# LitterLens

**Street-litter detection and material classification from ordinary phone photos, as a first step towards scoring how clean a place is.**

[![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Ultralytics 8.4](https://img.shields.io/badge/ultralytics-8.4.227-111F68)](https://docs.ultralytics.com/)
[![Dataset: TACO](https://img.shields.io/badge/dataset-TACO-2E7D32)](http://tacodataset.org/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kanakesh2006/Litter_Lens/blob/main/notebooks/train_colab.ipynb)

<p align="center">
  <img src="outputs/predictions_grid.jpg" alt="YOLOv8n predictions on held-out TACO test images: three good cases (top) and three failure cases (bottom)" width="100%">
  <br>
  <sub>YOLOv8n on held-out test images. White = ground truth, coloured = predictions. Top row: best cases. Bottom row: worst cases (scenes full of tiny cigarette butts).</sub>
</p>

---

## Contents

- [Project status](#project-status)
- [Problem and motivation](#problem-and-motivation)
- [Dataset](#dataset)
- [Approach](#approach)
- [Results](#results)
- [Cleanliness scoring](#cleanliness-scoring)
- [Limitations](#limitations)
- [How to run](#how-to-run)
- [Repository structure](#repository-structure)
- [Future work](#future-work)
- [Team and acknowledgements](#team-and-acknowledgements)

---

## Project status

The project is built in phases, following [PROJECT_SPEC.md](PROJECT_SPEC.md).

| Phase | What | Status |
|---|---|---|
| 0 | Environment, structure, pinned requirements | Done |
| 1 | TACO download, COCO→YOLO conversion, 5-class mapping, 70/15/15 split | Done |
| 2 | Colab training notebook and `train.py` CLI; YOLO26n and YOLOv8n trained on a T4 | Done |
| 3 | Test-split evaluation, comparison table, per-class AP, confusion matrix, failure analysis | Done |
| 4 | Cleanliness scoring (pure functions + unit tests) | Planned |
| 5 | Annotated video with live counts and score | Planned |
| 6 | Streamlit demo app | Planned |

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
 ┌──────────────────────┐   YOLOv8n or YOLO26n, fine-tuned on TACO-5
 │  YOLO detector        │   640 px input, ~44 ms/image on a laptop CPU
 └──────────────────────┘
            │  boxes + material class + confidence
            ▼
 ┌──────────────────────┐
 │  count per class      │   plastic · paper · metal · glass · other
 └──────────────────────┘
            │  counts + litter density (box area ÷ frame area)
            ▼
 ┌──────────────────────┐
 │  cleanliness score    │   0–100  →  Clean / Moderate / Dirty   (Phase 4)
 └──────────────────────┘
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

**YOLOv8n is the best model.** It is slightly more accurate on both mAP metrics, while YOLO26n is about 1 MB smaller and has higher precision. YOLO26n peaked early (epoch 16) and early-stopped, while YOLOv8n kept improving until epoch 35.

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

The grid at the top of this page is chosen automatically. Each test image with at least 3 labelled objects gets a per-image F1 score at IoU 0.5 (conf ≥ 0.35), balancing correct detections against misses and false alarms. The grid shows the three best and the three worst ([`predictions_grid.csv`](outputs/predictions_grid.csv)).

- **Good (F1 0.80–0.89):** large, isolated items with clear contrast: plastic items on sand, a red cup and a can on dry grass, a plastic cup on grass.
- **Failures (F1 0.00):** scenes with **18–37 tiny items**, such as cigarette butts scattered on pavement, gravel or sand. The model finds at most one object. These are exactly the "dirty" scenes a cleanliness score most needs to catch, which is the main limitation to address next.

### Training curves (YOLOv8n)

<p align="center"><img src="notebooks/results/runs/yolov8n/results.png" alt="YOLOv8n training and validation losses and metrics over 50 epochs" width="100%"></p>

---

## Cleanliness scoring

> **Planned for Phase 4.** This is the rule as specified; it will be implemented as pure, unit-tested functions in `src/scoring.py` with thresholds in `configs/scoring.yaml`.

```
raw   = min(100, total_count × 8 + litter_density × 400)
score = 100 − raw                      # 100 = spotless
label = Clean (≥ 75) · Moderate (40–74) · Dirty (< 40)
```

For video, a moving average over 15 frames keeps the label from flickering. The score is a **heuristic**: it has not been calibrated against human cleanliness ratings, and given the recall on small items above, it will under-count heavily littered scenes.

---

## Limitations

- **Small dataset.** 1,500 images, of which 1,050 are for training. Validation metrics plateau after about 15–35 epochs.
- **Small objects.** Half of all boxes are under 32×32 px at 640 px input. Cigarette butts and broken glass are largely missed.
- **Class imbalance.** Plastic makes up 47% of instances and absorbs misclassifications; glass has only 254 instances in total.
- **Outdoor conditions.** Lighting, shadows, wet surfaces and clutter (leaves, stones) cause both misses and false positives.
- **Non-deterministic training.** Images were cached in RAM to keep training fast on Colab. Ultralytics notes this can make results vary slightly between runs, even with a fixed seed.
- **Heuristic score.** The cleanliness score is not validated against human ratings.

---

## How to run

### 1. Set up

```bash
git clone https://github.com/kanakesh2006/Litter_Lens.git
cd Litter_Lens
python -m venv .venv
# Windows: .venv\Scripts\activate     Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt        # CPU-only PyTorch; training runs on Colab
```

The trained weights are included in `models/` (`yolov8n.pt`, `yolo26n.pt`), so you can skip straight to evaluation once the data is prepared.

### 2. Prepare the data (about 4.5 GB download)

```bash
git clone https://github.com/pedropro/TACO data/raw/TACO
cd data/raw/TACO && python download.py && cd ../../..   # re-run if it stops on a network error
python src/prepare_data.py      # COCO → YOLO, 5-class mapping, 70/15/15 split → data/yolo/
python src/check_labels.py      # renders boxes to outputs/label_check/ for a visual check
```

### 3. Train on Google Colab (T4)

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

### 4. Evaluate

```bash
python src/evaluate.py          # every model in models/ on the test split → outputs/
```

Every script supports `--help`.

---

## Repository structure

```
Litter_Lens/
├── PROJECT_SPEC.md              # full specification (source of truth)
├── requirements.txt             # pinned dependencies (CPU PyTorch)
├── configs/
│   └── class_map.yaml           # TACO category → 5-class mapping (reviewable)
├── src/
│   ├── prepare_data.py          # COCO → YOLO conversion, class merging, split
│   ├── check_labels.py          # draws labels on samples for a visual check
│   ├── train.py                 # training CLI (same settings as the notebook)
│   └── evaluate.py              # test-split evaluation and all result artefacts
├── notebooks/
│   ├── train_colab.ipynb        # Colab training notebook (clean)
│   ├── trained_colab.ipynb      # the same notebook, executed, with outputs
│   └── results/                 # Colab run folders, logs, test metrics, exported plots
├── models/
│   ├── yolov8n.pt               # best model (test mAP50 0.191)
│   └── yolo26n.pt
├── outputs/                     # tables, charts, confusion matrix, prediction grid, label checks
└── runs/eval/                   # Ultralytics test-split validation runs (CPU)
```

---

## Future work

- **More data**, especially close-ups of small litter, by combining TACO with other litter datasets.
- **Higher input resolution or tiled inference** (for example, `imgsz=960`) to recover cigarette butts and glass shards.
- **Object tracking** in video to avoid double-counting the same item across frames.
- **GPS-tagged litter maps** that aggregate detections into a cleanliness heat-map for a campus or district.
- **Calibrating the cleanliness score** against human ratings.

---

## Team and acknowledgements

**Team:** Kanakesh Kapaganti

- **Dataset:** TACO by Pedro F. Proença and Pedro Simões. See the [TACO repository](https://github.com/pedropro/TACO) for licence details.
- **Detector framework:** [Ultralytics](https://github.com/ultralytics/ultralytics) (YOLOv8, YOLO26).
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
