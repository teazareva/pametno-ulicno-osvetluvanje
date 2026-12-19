"""
Step 6 - Run the trained model live and drive the smart street lights.

Usage:
    python detect.py --weights runs/maketa/yolov8n_toys/weights/best.pt --source 0
    python detect.py --source 0 --serial COM3          # send to Arduino (Windows)
    python detect.py --source 0 --serial /dev/ttyUSB0  # Linux / Raspberry Pi

Each frame we compute, per street-light ZONE, how many cars / figures are in it,
and call on_zone_update(). Over serial it sends one line per change, e.g.:
    Z1:1,0     -> zone 1: car present, no figure
    Z2:0,1     -> zone 2: no car, figure present
Adapt ZONES and on_zone_update() to the street-light logic you already have.
"""
import argparse
import time

import cv2
from ultralytics import YOLO

# Zones as fractions of the image (x1, y1, x2, y2). Edit to match your street.
ZONES = {
    "Z1": (0.00, 0.0, 0.33, 1.0),
    "Z2": (0.33, 0.0, 0.66, 1.0),
    "Z3": (0.66, 0.0, 1.00, 1.0),
}
HOLD_SECONDS = 2.0  # keep a light on this long after the object leaves (avoids flicker)

ser = None


def on_zone_update(zone, has_car, has_figure):
    """Called only when a zone's state changes. Put your light logic here."""
    msg = f"{zone}:{int(has_car)},{int(has_figure)}"
    print(msg)
    if ser:
        ser.write((msg + "\n").encode())


def open_source(src):
    """Open a camera index the same way capture_images.py does (DirectShow on
    Windows), falling back to other backends. Exits with a clear message."""
    import platform
    if isinstance(src, int):
        system = platform.system()
        if system == "Windows":
            backends = [cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY]
        elif system == "Linux":
            backends = [cv2.CAP_V4L2, cv2.CAP_ANY]
        else:
            backends = [cv2.CAP_ANY]
        for be in backends:
            cap = cv2.VideoCapture(src, be)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                ok, _ = cap.read()
                if ok:
                    print(f"Camera {src} opened")
                    return cap
            cap.release()
        raise SystemExit(
            f"Camera {src} did not open.\n"
            f"  - Close other programs that use the camera (capture_images.py, Camera app, Teams, Zoom, browser).\n"
            f"  - Run  python capture_images.py --list  and use that number:  python detect.py --source N\n"
            f"  - Unplug the USB camera, plug it back in, and try again.")
    cap = cv2.VideoCapture(src)  # video file or stream URL
    if not cap.isOpened():
        raise SystemExit(f"Cannot open video source: {src}")
    return cap


def main():
    global ser
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default="runs/maketa/yolov8n_toys/weights/best.pt")
    ap.add_argument("--source", default="0")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--serial", default=None, help="serial port to the light controller")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--no-show", action="store_true")
    args = ap.parse_args()

    if args.serial:
        import serial  # pip install pyserial
        ser = serial.Serial(args.serial, args.baud, timeout=0.1)
        time.sleep(2)  # Arduino resets on connect

    model = YOLO(args.weights)
    names = model.names
    src = int(args.source) if args.source.isdigit() else args.source
    cap = open_source(src)

    last_seen = {z: [0.0, 0.0] for z in ZONES}  # [car, figure] timestamps
    state = {z: (False, False) for z in ZONES}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        h, w = frame.shape[:2]
        r = model.predict(frame, conf=args.conf, imgsz=args.imgsz, verbose=False)[0]
        now = time.time()

        for cls, (x1, y1, x2, y2) in zip(r.boxes.cls.tolist(), r.boxes.xyxy.tolist()):
            cx, cy = (x1 + x2) / 2 / w, (y1 + y2) / 2 / h
            for z, (zx1, zy1, zx2, zy2) in ZONES.items():
                if zx1 <= cx < zx2 and zy1 <= cy < zy2:
                    last_seen[z][int(cls)] = now

        for z in ZONES:
            new = (now - last_seen[z][0] < HOLD_SECONDS, now - last_seen[z][1] < HOLD_SECONDS)
            if new != state[z]:
                state[z] = new
                on_zone_update(z, *new)

        if not args.no_show:
            view = r.plot()
            for z, (zx1, zy1, zx2, zy2) in ZONES.items():
                on = any(state[z])
                cv2.rectangle(view, (int(zx1 * w), int(zy1 * h)), (int(zx2 * w) - 1, int(zy2 * h) - 1),
                              (0, 255, 255) if on else (90, 90, 90), 2)
                cv2.putText(view, f"{z} {'ON' if on else 'off'}", (int(zx1 * w) + 8, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255) if on else (160, 160, 160), 2)
            cv2.imshow("maketa detector (Q quit)", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
