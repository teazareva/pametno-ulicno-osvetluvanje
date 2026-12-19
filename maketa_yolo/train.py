"""
Step 5 - Train YOLOv8n on toy cars + small figures.

Usage:
    python train.py                       # defaults below
    python train.py --epochs 150 --imgsz 960 --batch 8
    python train.py --device cpu          # no GPU (slow, but works)

Result: runs/maketa/yolov8n_toys/weights/best.pt  (+ best.onnx / best_ncnn for Raspberry Pi)
"""
import argparse

import torch
from ultralytics import YOLO

from config import DATA_YAML, ROOT


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--imgsz", type=int, default=640,
                    help="use 960 if figures look tiny in the camera image")
    ap.add_argument("--batch", type=int, default=16, help="-1 = auto")
    ap.add_argument("--device", default=None, help="0, cpu, mps ... (auto if empty)")
    ap.add_argument("--name", default="yolov8n_toys")
    ap.add_argument("--export", default="onnx,ncnn", help="comma list, '' to skip")
    args = ap.parse_args()

    device = args.device or ("0" if torch.cuda.is_available()
                             else "mps" if torch.backends.mps.is_available() else "cpu")
    print(f"Training on: {device}")

    model = YOLO("yolov8n.pt")  # COCO-pretrained nano = transfer learning
    model.train(
        data=str(DATA_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        project=str(ROOT / "runs" / "maketa"),
        name=args.name,
        exist_ok=True,
        patience=30,            # stop early if no improvement for 30 epochs
        cos_lr=True,
        close_mosaic=10,
        # --- augmentations tuned for a tabletop model city seen from a pole ---
        hsv_h=0.02, hsv_s=0.7, hsv_v=0.5,   # paint colours + day/night lighting
        degrees=15.0,                        # camera tilt
        translate=0.1, scale=0.5,
        perspective=0.0005,                  # different viewing angles
        fliplr=0.5,
        flipud=0.3,                          # top-down view: upside-down is still valid
        mosaic=1.0, mixup=0.1, copy_paste=0.0,
        plots=True,
    )

    best = ROOT / "runs" / "maketa" / args.name / "weights" / "best.pt"
    print(f"\nBest weights: {best}")

    # Final score on the held-out test split (your own photos)
    m = YOLO(str(best))
    metrics = m.val(data=str(DATA_YAML), split="test", imgsz=args.imgsz, device=device)
    print(f"TEST  mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}")

    for fmt in filter(None, args.export.split(",")):
        try:
            m.export(format=fmt.strip(), imgsz=args.imgsz)
        except Exception as e:
            print(f"export {fmt} failed: {e}")


if __name__ == "__main__":
    main()
