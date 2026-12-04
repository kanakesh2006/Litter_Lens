"""Train a YOLO detector on the LitterLens dataset (same settings as notebooks/train_colab.ipynb).

Example:
    python src/train.py --model yolo26n.pt --epochs 50 --imgsz 640 --name yolo26n
    python src/train.py --model yolov8n.pt --epochs 50 --imgsz 640 --name yolov8n

Training is meant for a GPU (Colab T4). On CPU use --fraction for a quick smoke test only.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def is_unfinished(last_pt: Path) -> bool:
    """True if last.pt is from an interrupted run (finished runs have optimizer state stripped)."""
    ckpt = torch.load(last_pt, map_location="cpu", weights_only=False)
    return ckpt.get("optimizer") is not None and ckpt.get("epoch", -1) >= 0


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a YOLO model on data/yolo/data.yaml.")
    p.add_argument("--model", default="yolo26n.pt", help="base weights, e.g. yolo26n.pt or yolov8n.pt")
    p.add_argument("--data", type=Path, default=Path("data/yolo/data.yaml"))
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--patience", type=int, default=15)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--project", type=Path, default=Path("runs"), help="folder for Ultralytics run outputs")
    p.add_argument("--name", default=None, help="run name (default: model stem, e.g. yolo26n)")
    p.add_argument("--device", default=None, help="'0' for first GPU, 'cpu'; default = auto")
    p.add_argument("--cache", default="ram", choices=["ram", "disk", "none"],
                   help="cache resized images (TACO images are large; 'ram' speeds up epochs a lot)")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--fraction", type=float, default=1.0,
                   help="fraction of the train set to use (only for quick smoke tests)")
    p.add_argument("--models-dir", type=Path, default=Path("models"),
                   help="best.pt is copied here as <name>.pt after training")
    p.add_argument("--resume", action="store_true",
                   help="resume an interrupted run from <project>/<name>/weights/last.pt")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    name = args.name or Path(args.model).stem
    run_dir = args.project.resolve() / name

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"--resume given but {last} does not exist")
        # resume=True on a finished checkpoint silently starts a fresh default training,
        # so refuse unless the checkpoint still holds optimizer state.
        if not is_unfinished(last):
            raise SystemExit(f"{last} is from a finished run; nothing to resume")
        print(f"Resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(args.data.resolve()),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            patience=args.patience,
            seed=args.seed,
            deterministic=True,
            project=str(args.project.resolve()),
            name=name,
            exist_ok=True,
            device=args.device,
            cache=False if args.cache == "none" else args.cache,
            workers=args.workers,
            fraction=args.fraction,
            plots=True,
        )

    best = run_dir / "weights" / "best.pt"
    if not best.exists():
        raise SystemExit(f"Training finished but {best} was not found")
    args.models_dir.mkdir(parents=True, exist_ok=True)
    dst = args.models_dir / f"{name}.pt"
    shutil.copy2(best, dst)
    print(f"Copied {best} -> {dst} ({dst.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
