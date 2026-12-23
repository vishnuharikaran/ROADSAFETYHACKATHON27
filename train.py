"""Fine-tune a pretrained Ultralytics YOLO model on road-marking data.

Supported dataset sources (download manually, then train offline — no API key):
1. CeyMo (Sri Lankan road markings):
   https://github.com/oshadajay/CeyMo
   Convert CeyMo annotations to YOLO format with a `data.yaml` file.
2. Roboflow Universe road-marking-detection-hkcks:
   https://universe.roboflow.com/yolo-tpjvt/road-marking-detection-hkcks
   Export/download in YOLOv8 format and extract locally (contains `data.yaml`).

Example:
    python train.py --data data/raw/road_markings/data.yaml --base-model yolov8n.pt --epochs 30
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fine-tune Ultralytics YOLO on CeyMo or Roboflow road-marking data."
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Path to YOLO-format data.yaml (from CeyMo or road-marking-detection-hkcks).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="yolov8n.pt",
        help="Pretrained Ultralytics base weights (e.g. yolov8n.pt or yolov8n-seg.pt).",
    )
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs.")
    parser.add_argument("--imgsz", type=int, default=640, help="Training image size.")
    parser.add_argument("--batch", type=int, default=16, help="Batch size.")
    parser.add_argument("--workers", type=int, default=0, help="DataLoader worker processes (0 avoids Windows CUDA DLL paging errors).")
    parser.add_argument("--device", type=str, default=None, help="Training device ('cpu', '0', etc.).")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("models/ceymo_yolo.pt"),
        help="Destination path for best trained weights (default: models/ceymo_yolo.pt).",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.data.is_file():
        raise FileNotFoundError(
            f"Dataset YAML not found: {args.data}\n"
            "Download CeyMo (https://github.com/oshadajay/CeyMo) or\n"
            "Roboflow (https://universe.roboflow.com/yolo-tpjvt/road-marking-detection-hkcks)\n"
            "in YOLOv8 format and pass the path to its data.yaml."
        )

    from ultralytics import YOLO

    model = YOLO(args.base_model)
    train_kwargs: dict[str, object] = {
        "data": str(args.data),
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "workers": args.workers,
        "project": "outputs/train",
        "name": "road_markings",
        "exist_ok": True,
    }
    if args.device is not None:
        train_kwargs["device"] = args.device

    results = model.train(**train_kwargs)
    best_weights = Path(getattr(results, "save_dir", "outputs/train/road_markings")) / "weights" / "best.pt"
    if not best_weights.is_file():
        raise RuntimeError(f"Training finished but best weights were not found at {best_weights}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best_weights, args.out)
    print(f"Saved best weights to {args.out}")
    print("Set `detection.mode: yolo` in config.yaml to use these weights.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
