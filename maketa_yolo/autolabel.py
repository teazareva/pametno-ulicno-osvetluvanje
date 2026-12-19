"""
Step 2 - Pre-label your own photos automatically, then correct them by hand.

A big COCO-pretrained YOLO already recognizes many toy cars as "car" and many
figures as "person". We use it to draw first-guess boxes so you only have to
fix mistakes instead of drawing every box.

Usage:
    python autolabel.py                 # labels data/raw/*.jpg
    python autolabel.py --conf 0.15     # lower = more boxes (more to delete)

Then open data/raw in a labeling tool and FIX the boxes:
    pip install labelImg   ->  labelImg data/raw data/classes.txt   (YOLO format)
  or upload to Roboflow / CVAT / Label Studio and export "YOLOv8".
Every image must end up with a .txt file of the same name (empty = no objects).
"""
import argparse

from ultralytics import YOLO

from config import RAW_DIR, CLASSES, IMAGE_EXTS, ROOT

# COCO ids -> our ids
COCO_TO_OURS = {2: 0, 7: 0, 5: 0,   # car, truck, bus -> toy_car
                0: 1}               # person          -> figure


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="yolov8x.pt", help="big model = better first guesses")
    ap.add_argument("--conf", type=float, default=0.20)
    ap.add_argument("--overwrite", action="store_true", help="replace existing .txt labels")
    args = ap.parse_args()

    (ROOT / "data").mkdir(exist_ok=True)
    (ROOT / "data" / "classes.txt").write_text("\n".join(CLASSES) + "\n")

    images = [p for p in sorted(RAW_DIR.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    model = YOLO(args.model)
    done = 0
    for img in images:
        txt = img.with_suffix(".txt")
        if txt.exists() and not args.overwrite:
            continue
        r = model.predict(str(img), conf=args.conf, imgsz=1280, verbose=False)[0]
        lines = []
        for cls, box in zip(r.boxes.cls.tolist(), r.boxes.xywhn.tolist()):
            if int(cls) in COCO_TO_OURS:
                x, y, w, h = box
                lines.append(f"{COCO_TO_OURS[int(cls)]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        txt.write_text("\n".join(lines) + ("\n" if lines else ""))
        done += 1
    print(f"Pre-labeled {done} images. Now review/fix them in a labeling tool!")


if __name__ == "__main__":
    main()
