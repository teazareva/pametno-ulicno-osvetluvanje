"""
Simple YOLO labeling tool (replacement for labelImg, works on Python 3.12).
Only needs OpenCV.

Usage:
    python label_tool.py                 # all images in data/raw
    python label_tool.py --start 120     # start from image number 120
    python label_tool.py --unlabeled     # only images that have no boxes yet

Mouse:
    LEFT drag            = draw a new box with the current class
    RIGHT click on box   = delete that box
Keys:
    1 = class toy_car    2 = class figure   (current class for new boxes)
    T = switch class of the box under the mouse
    D or ->  = save + next image      A or <- = save + previous image
    S = save     U = undo last box     Q / ESC = save + quit
Labels are saved automatically as .txt next to each image (YOLO format).
"""
import argparse
from pathlib import Path

import cv2
import numpy as np

try:
    from config import RAW_DIR, CLASSES, IMAGE_EXTS
except ImportError:
    RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"
    CLASSES = ["toy_car", "figure"]
    IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

COLORS = [(0, 200, 255), (60, 220, 60), (255, 120, 0), (200, 0, 200)]
MAX_W, MAX_H = 1400, 850
WIN = "label_tool  (1=car 2=figure  D/A next/prev  right-click delete  Q quit)"

KEY_LEFT = {2424832, 65361, 81}
KEY_RIGHT = {2555904, 65363, 83}


def imread_unicode(path):
    """cv2.imread fails on Windows paths with Cyrillic letters; this works."""
    try:
        data = np.fromfile(str(path), dtype=np.uint8)
    except OSError:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR) if data.size else None


def load_boxes(txt):
    boxes = []
    if txt.exists():
        for line in txt.read_text().splitlines():
            p = line.split()
            if len(p) == 5:
                boxes.append([int(p[0])] + [float(v) for v in p[1:]])
    return boxes


def save_boxes(txt, boxes):
    lines = [f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}" for c, x, y, w, h in boxes]
    txt.write_text("\n".join(lines) + ("\n" if lines else ""))


class State:
    def __init__(self):
        self.boxes = []
        self.cls = 1
        self.drag_start = None
        self.mouse = (0, 0)
        self.scale = 1.0
        self.img_w = self.img_h = 1
        self.dirty = False


S = State()


def box_at(px, py):
    """Index of the smallest box containing the point (display coords), or None."""
    best, best_area = None, None
    for i, (c, x, y, w, h) in enumerate(S.boxes):
        x1, y1 = (x - w / 2) * S.img_w * S.scale, (y - h / 2) * S.img_h * S.scale
        x2, y2 = (x + w / 2) * S.img_w * S.scale, (y + h / 2) * S.img_h * S.scale
        if x1 <= px <= x2 and y1 <= py <= y2:
            area = w * h
            if best is None or area < best_area:
                best, best_area = i, area
    return best


def on_mouse(event, px, py, flags, _):
    S.mouse = (px, py)
    if event == cv2.EVENT_LBUTTONDOWN:
        S.drag_start = (px, py)
    elif event == cv2.EVENT_LBUTTONUP and S.drag_start:
        (ax, ay), S.drag_start = S.drag_start, None
        dw, dh = S.img_w * S.scale, S.img_h * S.scale
        x1, x2 = sorted((max(0, min(ax, px)), min(dw, max(ax, px))))
        y1, y2 = sorted((max(0, min(ay, py)), min(dh, max(ay, py))))
        if x2 - x1 > 4 and y2 - y1 > 4:
            S.boxes.append([S.cls, (x1 + x2) / 2 / dw, (y1 + y2) / 2 / dh,
                            (x2 - x1) / dw, (y2 - y1) / dh])
            S.dirty = True
    elif event == cv2.EVENT_RBUTTONDOWN:
        i = box_at(px, py)
        if i is not None:
            S.boxes.pop(i)
            S.dirty = True


def draw(img, idx, total, name):
    view = cv2.resize(img, None, fx=S.scale, fy=S.scale) if S.scale != 1 else img.copy()
    dw, dh = view.shape[1], view.shape[0]
    hover = box_at(*S.mouse)
    for i, (c, x, y, w, h) in enumerate(S.boxes):
        col = COLORS[c % len(COLORS)]
        p1 = (int((x - w / 2) * dw), int((y - h / 2) * dh))
        p2 = (int((x + w / 2) * dw), int((y + h / 2) * dh))
        cv2.rectangle(view, p1, p2, col, 3 if i == hover else 2)
        label = CLASSES[c] if c < len(CLASSES) else str(c)
        cv2.putText(view, label, (p1[0] + 2, max(14, p1[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2)
    if S.drag_start:
        cv2.rectangle(view, S.drag_start, S.mouse, COLORS[S.cls % len(COLORS)], 1)
    n_car = sum(b[0] == 0 for b in S.boxes)
    n_fig = sum(b[0] == 1 for b in S.boxes)
    bar = (f"[{idx + 1}/{total}] {name}   NEW BOX CLASS: {CLASSES[S.cls]}   "
           f"cars={n_car} figures={n_fig}")
    cv2.rectangle(view, (0, 0), (dw, 26), (0, 0, 0), -1)
    cv2.putText(view, bar, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                COLORS[S.cls % len(COLORS)], 1, cv2.LINE_AA)
    return view


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default=str(RAW_DIR))
    ap.add_argument("--start", type=int, default=1, help="image number to start at (1 = first)")
    ap.add_argument("--unlabeled", action="store_true", help="only images without any boxes")
    args = ap.parse_args()

    folder = Path(args.dir)
    images = [p for p in sorted(folder.iterdir()) if p.suffix.lower() in IMAGE_EXTS]
    if args.unlabeled:
        images = [p for p in images if not load_boxes(p.with_suffix(".txt"))]
    if not images:
        raise SystemExit(f"No images found in {folder}")

    cv2.namedWindow(WIN, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(WIN, on_mouse)
    idx = max(0, min(args.start - 1, len(images) - 1))

    while True:
        path = images[idx]
        img = imread_unicode(path)
        if img is None:
            print(f"cannot read {path.name}, skipping")
            images.pop(idx)
            if not images:
                raise SystemExit("No readable images.")
            idx = min(idx, len(images) - 1)
            continue
        S.img_h, S.img_w = img.shape[:2]
        S.scale = min(1.0, MAX_W / S.img_w, MAX_H / S.img_h)
        txt = path.with_suffix(".txt")
        S.boxes = load_boxes(txt)
        S.dirty = not txt.exists()  # make sure every image gets a .txt
        move = 0
        while move == 0:
            cv2.imshow(WIN, draw(img, idx, len(images), path.name))
            k = cv2.waitKeyEx(20)
            if k == -1:
                if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                    move = 99
                continue
            ch = k & 0xFF
            if ch == ord("1"):
                S.cls = 0
            elif ch == ord("2"):
                S.cls = 1
            elif ch in (ord("t"), ord("T")):
                i = box_at(*S.mouse)
                if i is not None:
                    S.boxes[i][0] = 1 - S.boxes[i][0] if len(CLASSES) == 2 else (S.boxes[i][0] + 1) % len(CLASSES)
                    S.dirty = True
            elif ch in (ord("u"), ord("U")) and S.boxes:
                S.boxes.pop()
                S.dirty = True
            elif ch in (ord("s"), ord("S")):
                save_boxes(txt, S.boxes)
                S.dirty = False
                print(f"saved {txt.name}")
            elif k in KEY_RIGHT or ch in (ord("d"), ord("D")):
                move = 1
            elif k in KEY_LEFT or ch in (ord("a"), ord("A")):
                move = -1
            elif ch in (ord("q"), ord("Q"), 27):
                move = 99
        if S.dirty:
            save_boxes(txt, S.boxes)
            print(f"saved {txt.name}  ({len(S.boxes)} boxes)")
        if move == 99:
            break
        idx = max(0, min(len(images) - 1, idx + move))

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
