# LitterLens: Street Litter Detection & Cleanliness Scoring

> **For Claude Code:** this file is the single source of truth for the project. Read it fully before writing code. Build it phase by phase (Phase 0 → Phase 6). After each phase, run that phase's acceptance checks and stop to report what was done before moving on. Do not skip ahead. Do not add features not listed here.

---

## 1. Project overview

**What:** A computer vision system that detects litter in street, campus and park images or video, classifies each item by material, counts it, and gives each scene a **cleanliness score** (Clean / Moderate / Dirty).

**Why we built it:** Campus and municipal cleaning teams usually clean on fixed schedules, not where litter actually piles up. A detector that runs on ordinary phone or CCTV footage can show *where* and *how much* litter there is, so teams can prioritise. It's also a practical exercise in fine-tuning a modern object detector on a small, difficult, real-world dataset.

**Team:** Monish R, Kanakesh Kapaganti
**Time budget:** about 4–5 hours of hands-on work (plus GPU training time on Colab)

### Goals
1. Fine-tune a YOLO detector (YOLO26n, with YOLOv8n as a comparison baseline) on the TACO litter dataset, merged into 5 material classes.
2. Evaluate properly: mAP@0.5, mAP@0.5:0.95, precision, recall, per-class AP, confusion matrix.
3. Count litter per image or frame and compute a cleanliness score.
4. Produce an annotated demo video with live counts and score.
5. Provide a small Streamlit app: upload an image or video → detections, counts, score.
6. Write a clean README with results.

### Non-goals (do NOT build)
- No segmentation masks (detection boxes only).
- No custom data collection or labelling.
- No cloud deployment, database, login or mobile app.
- No hyperparameter sweeps beyond what's listed.

---

## 2. Dataset: TACO (Trash Annotations in Context)

- About 1,500 high-resolution images, about 4,800 annotations, taken mostly on phones in real outdoor scenes (roads, woods, beaches).
- 60 litter categories grouped into 28 supercategories.
- Annotations are in **COCO JSON** format (`annotations.json`), with bounding boxes and segmentation.
- Licence: check the source you download from (the TACO repo and Zenodo). Cite the paper in the README:
  `Proença, P. F., & Simões, P. (2020). TACO: Trash Annotations in Context for Litter Detection. arXiv:2003.06975.`

### How to get it (pick ONE, in this order of preference)
**A. Official TACO repo (recommended, full control over classes)**
1. `git clone https://github.com/pedropro/TACO` into `data/raw/TACO`.
2. Run its downloader (`python download.py`) to fetch images. Images are hosted on Flickr, so some may fail. That's acceptable if at least 1,300 images download. Log the count.
3. The annotations file is `data/raw/TACO/data/annotations.json`.
4. If the Flickr download fails badly, use the Zenodo archive of TACO instead (search "TACO Zenodo"; ask the user to download it manually if the network blocks it).

**B. Fallback: Roboflow Universe YOLO export of TACO**
Only if A fails. The user downloads a YOLO-format export manually. The class names will differ, so the class-merging step (Phase 1) must then remap from that export's `data.yaml` names instead of COCO categories.

### Known dataset pitfalls (handle these)
- **Category IDs start at 0 in TACO.** Do NOT use `ultralytics.data.converter.convert_coco` blindly: it assumes IDs start at 1. Write our own converter (Phase 1).
- **Phone images can carry EXIF rotation.** After conversion, render 10 random images with their boxes drawn and save them to `outputs/label_check/` so a human can visually confirm the boxes line up. If they're misaligned, apply EXIF orientation consistently when reading image sizes.
- **Many small objects** (cigarettes, bottle caps). Note this as a known limitation in the README.
- **Class imbalance:** plastic dominates. Report per-class AP so this is visible.

---

## 3. Class mapping: 60 categories → 5 classes

Final classes (index order is fixed, never reorder):

| idx | class | includes (by TACO category name, case-insensitive keyword match) |
|---|---|---|
| 0 | `plastic` | plastic bottle, plastic bag & wrapper, plastic film, other plastic, plastic container, plastic lid, plastic straw, plastic cup, plastic utensils, squeezable tube, styrofoam, plastic gloves, crisp packet, six pack rings, blister pack, tupperware, spread tub, disposable food container |
| 1 | `paper` | paper, carton, paper bag, paper cup, paper straw, cardboard, egg carton, pizza box, magazine, normal paper, tissues, wrapping paper, toilet tube, corrugated, drink carton, meal carton |
| 2 | `metal` | can, drink can, food can, aerosol, aluminium foil, aluminium blister pack, metal bottle cap, metal lid, pop tab, scrap metal |
| 3 | `glass` | glass bottle, broken glass, glass jar, glass cup |
| 4 | `other` | cigarette, food waste, shoe, rope & strings, battery, unlabeled litter, and anything not matched above |

**Implementation rules**
1. First, print the full list of TACO category names, with their supercategory, to `outputs/taco_categories.txt`.
2. Implement the mapping in `configs/class_map.yaml` as an explicit `category_name → class_idx` dictionary (not just keywords), generated once from the rules above and then saved so a human can review and edit it.
3. Any category not explicitly mapped → `other` (4). Log every such fallback.
4. Print and save the final per-class instance counts (train/val/test) to `outputs/class_distribution.csv`.

---

## 4. Tech stack

- Python 3.10+
- `ultralytics` (latest; supports YOLO26 weights `yolo26n.pt` and YOLOv8 weights `yolov8n.pt`)
- `opencv-python`, `numpy`, `pandas`, `matplotlib`, `pyyaml`, `tqdm`, `Pillow`
- `streamlit` (demo app)
- Training runs on **Google Colab (T4 GPU)**. Everything else runs locally on CPU.

Pin versions in `requirements.txt` after installing (use `pip freeze` for just these packages).

---

## 5. Repository structure

```
litterlens/
├── PROJECT_SPEC.md          # this file
├── README.md
├── requirements.txt
├── configs/
│   ├── class_map.yaml       # TACO category → 5-class mapping
│   └── scoring.yaml         # cleanliness thresholds
├── data/
│   ├── raw/TACO/            # cloned repo + images (gitignored)
│   └── yolo/                # converted dataset (gitignored)
│       ├── images/{train,val,test}/
│       ├── labels/{train,val,test}/
│       └── data.yaml
├── src/
│   ├── prepare_data.py      # COCO → YOLO conversion, class merging, splitting
│   ├── check_labels.py      # draws boxes on random samples for visual check
│   ├── train.py             # trains a model given model name + epochs
│   ├── evaluate.py          # runs val on test split, saves metrics + comparison table
│   ├── scoring.py           # cleanliness score logic (pure functions, unit-tested)
│   ├── infer_video.py       # annotated video with counts + score overlay
│   └── app.py               # Streamlit demo
├── notebooks/
│   └── train_colab.ipynb    # end-to-end Colab training notebook
├── tests/
│   └── test_scoring.py
├── models/                  # best.pt files copied here after training (gitignored if large)
└── outputs/                 # metrics, plots, demo video, label checks
```

Add a `.gitignore` covering `data/`, `runs/`, `models/*.pt`, `outputs/*.mp4`, `__pycache__/`, `.venv/`.

---

## 6. Build phases

### Phase 0: Setup (≈10 min)
- Create the structure above, `requirements.txt`, `.gitignore`, and a virtual environment.
- **Accept when:** `python -c "import ultralytics, cv2, streamlit"` works.

### Phase 1: Data preparation (≈45 min)
`src/prepare_data.py`:
1. Load `annotations.json`. Dump the category list (see §3).
2. Build or load `configs/class_map.yaml`.
3. For each image: read its true size (respect EXIF), convert each COCO bbox `[x, y, w, h]` (pixels, top-left) → YOLO `class cx cy w h` (normalised 0–1). Skip boxes smaller than 2 px or with invalid coordinates, and log them.
4. Skip images whose file is missing (failed downloads), and log the count.
5. Split **by image**, 70 / 15 / 15 train/val/test, with `random.seed(42)`.
6. Copy or symlink images and write labels into `data/yolo/...`.
7. Write `data/yolo/data.yaml` with `path` (absolute), `train`, `val`, `test`, and `names: {0: plastic, 1: paper, 2: metal, 3: glass, 4: other}`.

`src/check_labels.py`: draw the boxes on 10 random train images → `outputs/label_check/`.

- **Accept when:** the split counts are printed, `class_distribution.csv` exists, the label-check images show boxes correctly on the litter, and `yolo val model=yolo26n.pt data=data/yolo/data.yaml` scans the dataset without errors (the mAP will be near zero; that's fine).

### Phase 2: Training notebook (≈15 min to write; training runs on Colab)
`notebooks/train_colab.ipynb`, with cells to:
1. Install `ultralytics`. Mount Google Drive.
2. Unzip the prepared `data/yolo` folder (the user uploads it as a zip to Drive).
3. Fix the `path` in `data.yaml` for Colab.
4. Train **YOLO26n**: `epochs=50, imgsz=640, batch=16, patience=15, seed=42, project=/content/drive/MyDrive/litterlens/runs, name=yolo26n`.
5. Train **YOLOv8n** with identical settings, `name=yolov8n`.
6. Run `model.val(split="test")` for both and print mAP50, mAP50-95, precision and recall.
7. Copy both `best.pt` files and the result plots to Drive.

`src/train.py`: the same training logic as a CLI (`--model yolo26n.pt --epochs 50 --imgsz 640 --name yolo26n`) so it can also run locally if a GPU exists.

- **Accept when:** the notebook runs top to bottom on a fresh Colab T4 session, and both `best.pt` files are saved.
- **Optional if time allows:** retrain YOLO26n at `imgsz=960` to test whether it helps small objects. Add it to the comparison table.

### Phase 3: Evaluation (≈20 min)
`src/evaluate.py`:
1. For each model in `models/` run `val` on the **test** split.
2. Save `outputs/results_table.csv` and a markdown version with: model, mAP50, mAP50-95, precision, recall, inference ms/image (CPU), and model size (MB).
3. Save per-class AP50 for the best model → `outputs/per_class_ap.csv`, plus a bar chart.
4. Copy the confusion matrix and PR-curve images from the Ultralytics run folder into `outputs/`.
5. Save a grid of 6 test predictions (3 good, 3 failure cases) → `outputs/predictions_grid.jpg`, so the README can discuss failures honestly.

- **Accept when:** all files above exist, and the table has a row for each trained model.

### Phase 4: Cleanliness scoring (≈20 min)
`src/scoring.py`, pure functions with no I/O:
- `count_by_class(detections, conf_thresh) -> dict[str, int]`
- `litter_density(detections, frame_w, frame_h) -> float`: total box area ÷ frame area.
- `cleanliness_score(total_count, density, cfg) -> tuple[str, float]`: returns a label and a 0–100 score, where 100 = spotless.
  - Default rule (in `configs/scoring.yaml`, editable):
    - `raw = min(100, total_count * 8 + density * 400)`; `score = 100 - raw`
    - `Clean` if score ≥ 75, `Moderate` if 40–74, `Dirty` if < 40.
- `smooth(scores, window=15) -> float`: moving average for video so the label doesn't flicker.

`tests/test_scoring.py`: tests for an empty frame (Clean, 100), a heavy-litter frame (Dirty), a borderline case, and smoothing.

- **Accept when:** `pytest` passes.

### Phase 5: Video inference and demo (≈30 min)
`src/infer_video.py --model models/best.pt --source input.mp4 --out outputs/demo.mp4 --conf 0.35`:
1. For each frame, run the detector and draw boxes coloured by class with labels.
2. Overlay a top-left panel showing per-class counts, total count, and the smoothed score with a coloured label (green / amber / red).
3. Write the output video at the source FPS. Print the average processing FPS.
4. Also save `outputs/demo_frames.csv`: frame number, counts per class, score.

Test footage: the user records a 20–40 second phone clip of a campus road or park. If none is available, use test-split images stitched into a short slideshow video (also write a helper for this, `--images-dir` mode).

- **Accept when:** `outputs/demo.mp4` plays with boxes, counts and score visible.

### Phase 6: Streamlit app and README (≈40 min)
`src/app.py`:
- Sidebar: model selector (any `.pt` in `models/`), confidence slider (0.1–0.9, default 0.35).
- Main: upload an image (jpg/png) **or** a short video (mp4, ≤ 30 s).
- Image: show the annotated image, a per-class count table, and the cleanliness label and score as a metric.
- Video: process with the same logic as `infer_video.py`, show the output video, and a line chart of the score over time.
- Run with: `streamlit run src/app.py`.

`README.md` sections:
1. Title + one-line pitch + demo GIF (make a 10-second GIF from `demo.mp4` with OpenCV or ffmpeg).
2. Problem & motivation (from §1).
3. Dataset (TACO, class merging table, distribution chart, citation).
4. Approach (pipeline diagram in text: image → YOLO → counts → score).
5. Results: comparison table, per-class AP chart, confusion matrix, good and failure examples.
6. Cleanliness scoring explanation + its limits (it's heuristic, not calibrated against human ratings).
7. Limitations: small dataset, small objects, class imbalance, outdoor lighting.
8. How to run (setup, prepare data, train on Colab, evaluate, demo, app).
9. Future work: larger dataset, tracking to avoid double-counting in video, GPS-tagged litter maps.
10. Team + acknowledgements.

- **Accept when:** a fresh clone, following the README, can run the app with a provided `best.pt`.

---

## 7. Coding standards
- Every script has `argparse` with sensible defaults and a `--help`.
- No hard-coded absolute paths except through CLI args or the config.
- Use `pathlib`. Log with `print` or `logging`, and include counts at each step.
- Keep the functions in `scoring.py` pure and typed.
- Fix random seeds (42) wherever randomness is used.
- Don't commit datasets, model weights or large videos.

## 8. Expected results (set expectations honestly)
TACO is a small, hard dataset (cluttered outdoor scenes, tiny objects), so mAP will be **modest**. Merging to 5 classes helps. The value of this project is a correct pipeline, honest evaluation and a clear demo, not a record mAP. Always report the real numbers, and discuss failure cases in the README.

## 9. Final deliverables checklist
- [ ] `data/yolo/data.yaml` + converted dataset
- [ ] Two trained models (YOLO26n, YOLOv8n) + comparison table
- [ ] Per-class AP chart, confusion matrix, prediction grid
- [ ] `scoring.py` + passing tests
- [ ] `outputs/demo.mp4` + demo GIF
- [ ] Working Streamlit app
- [ ] README with results and limitations
- [ ] Public GitHub repo
