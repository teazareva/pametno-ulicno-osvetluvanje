"""
Step 1 - Photograph YOUR toy cars and figures on the maketa, from all angles.

This is the most important data: same camera, same lighting, same street surface
as the real smart street light setup. Aim for 300+ images total.

By default this uses a USB-connected camera and skips the laptop's built-in one.

Usage:
    python capture_images.py --list                    # show all cameras found
    python capture_images.py                           # first USB camera (auto)
    python capture_images.py --name logitech           # USB camera whose name contains "logitech"
    python capture_images.py --camera 2                # force a camera index
    python capture_images.py --auto 1.5                # auto-shot every 1.5 s

Click the camera window first, then:
  SPACE or LEFT-CLICK = save photo   A = toggle auto mode   N = next camera   Q / ESC = quit
Every save is checked on disk; a green border flashes when a photo is really saved.

Tips for "all angles":
  * Rotate each car 360 deg in ~8 steps (front, front-3/4, side, rear-3/4, rear...).
  * Shoot from the street-light height AND lower/side angles.
  * Mix: 1 object, several objects, cars partly hidden behind figures/buildings.
  * Change lighting: daylight, lamp only, dim (night mode of the street lights).
  * Take ~10% "empty street" shots (no objects) - they reduce false alarms.
"""
import argparse
import os
import platform
import time
from datetime import datetime
from pathlib import Path

import cv2

try:
    from config import RAW_DIR
except ImportError:  # works on its own too, without config.py
    RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"

SYSTEM = platform.system()  # "Windows", "Linux", "Darwin"

# Names that usually mean the laptop's own camera (it is often USB internally too).
BUILTIN_KEYWORDS = ["integrated", "built-in", "builtin", "internal", "facetime",
                    "ir camera", "infrared", "front", "user facing", "laptop", "truevision"]
MAX_INDEX = 10  # how many camera indices to probe


def backend():
    if SYSTEM == "Windows":
        return cv2.CAP_DSHOW         # same order as the DirectShow device names
    if SYSTEM == "Linux":
        return cv2.CAP_V4L2
    if SYSTEM == "Darwin":
        return cv2.CAP_AVFOUNDATION
    return cv2.CAP_ANY


def can_open(index):
    cap = cv2.VideoCapture(index, backend())
    ok = cap.isOpened() and cap.read()[0]
    cap.release()
    return ok


def list_cameras():
    """Return a list of dicts: {index, name, usb (True/False/None = unknown)}."""
    cams = []

    if SYSTEM == "Linux":
        for dev in sorted(Path("/sys/class/video4linux").glob("video*"),
                          key=lambda p: int(p.name[5:])):
            idx = int(dev.name[5:])
            name = (dev / "name").read_text().strip() if (dev / "name").exists() else "?"
            is_usb = "/usb" in str((dev / "device").resolve())
            if can_open(idx):  # skips metadata-only /dev/videoN nodes
                cams.append({"index": idx, "name": name, "usb": is_usb})
        return cams

    names = []
    if SYSTEM == "Windows":
        try:
            from pygrabber.dshow_graph import FilterGraph  # pip install pygrabber
            names = FilterGraph().get_input_devices()
        except Exception:
            names = []

    for idx in range(MAX_INDEX):
        if can_open(idx):
            name = names[idx] if idx < len(names) else f"Camera {idx}"
            cams.append({"index": idx, "name": name, "usb": None})
    return cams


def is_builtin(cam):
    return any(k in cam["name"].lower() for k in BUILTIN_KEYWORDS)


def pick_usb_camera(cams, name_filter=None):
    if name_filter:
        for c in cams:
            if name_filter.lower() in c["name"].lower():
                return c
        raise SystemExit(f"No camera with '{name_filter}' in its name. Run with --list.")

    def generic(c):
        return c["name"] == f"Camera {c['index']}"

    # 1) Linux: really on the USB bus and not named like a built-in camera
    # 2) Windows with names: named, and not named like a built-in camera
    # 3) no names (macOS / Windows without pygrabber): index 0 is normally
    #    the laptop camera, so take any other one
    rules = [
        lambda c: c["usb"] is True and not is_builtin(c),
        lambda c: c["usb"] is None and not generic(c) and not is_builtin(c),
        lambda c: c["usb"] is None and generic(c) and c["index"] != 0,
    ]
    for rule in rules:
        found = [c for c in cams if rule(c)]
        if found:
            if len(found) > 1:
                print("Several USB cameras found - using the last plugged in. "
                      "Use --name or --camera to choose, or press N to switch.")
            return found[-1]  # cameras plugged in later get higher indices
    if cams:
        print("WARNING: no USB camera found - is it plugged in? Using the only camera available.")
        return cams[0]
    raise SystemExit("No cameras found.")


def open_camera(index, width, height):
    cap = cv2.VideoCapture(index, backend())
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))  # USB cams: full res + fps
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    if not cap.isOpened():
        raise SystemExit(f"Cannot open camera {index}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"Using camera {index} at {w}x{h}")
    return cap


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", default="auto",
                    help="'auto' = first USB camera, a camera index, or a video/RTSP URL")
    ap.add_argument("--name", default=None, help="pick the camera whose name contains this text")
    ap.add_argument("--list", action="store_true", help="list cameras and exit")
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--auto", type=float, default=0.0, help="seconds between auto shots (0 = off)")
    ap.add_argument("--out", default=None, help="folder to save photos in (default: data/raw)")
    args = ap.parse_args()

    if args.list or args.camera == "auto" or args.name:
        cams = list_cameras()
        for c in cams:
            kind = {True: "USB", False: "not USB", None: "?"}[c["usb"]]
            tag = "  (looks built-in)" if is_builtin(c) else ""
            print(f"  [{c['index']}] {c['name']}  [{kind}]{tag}")
        if args.list:
            return
    else:
        cams = []

    if args.camera.isdigit():
        src = int(args.camera)
    elif args.camera == "auto" or args.name:
        cam = pick_usb_camera(cams, args.name)
        print(f"Selected: [{cam['index']}] {cam['name']}")
        src = cam["index"]
    else:
        src = args.camera  # URL / video file

    if isinstance(src, int):
        cap = open_camera(src, args.width, args.height)
    else:
        cap = cv2.VideoCapture(src)
        if not cap.isOpened():
            raise SystemExit(f"Cannot open {src}")

    out_dir = Path(args.out).resolve() if args.out else RAW_DIR.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    count = len([p for p in out_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    print("\n" + "=" * 70)
    print(f"PHOTOS WILL BE SAVED TO:\n   {out_dir}")
    print(f"Already in that folder: {count} photos")
    print("CLICK ON THE CAMERA WINDOW FIRST, then press SPACE or left-click to save.")
    print("=" * 70 + "\n")

    win = "capture - click here, then SPACE / left-click = save, A = auto, N = next cam, Q = quit"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    clicked = {"shot": False}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicked["shot"] = True
    cv2.setMouseCallback(win, on_mouse)

    auto = args.auto > 0
    last = 0.0
    flash_until = 0.0
    status = ""

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Camera stopped sending frames (unplugged?).")
            break

        view = frame.copy()
        if time.time() < flash_until:  # green border = photo saved
            cv2.rectangle(view, (0, 0), (view.shape[1] - 1, view.shape[0] - 1), (0, 255, 0), 12)
        cv2.putText(view, f"cam {src}   saved: {count}   auto: {'ON' if auto else 'off'}",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        if status:
            cv2.putText(view, status, (10, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 0) if status.startswith("SAVED") else (0, 0, 255), 2)
        cv2.imshow(win, view)
        key = cv2.waitKey(1) & 0xFF

        shoot = (key == ord(" ") or clicked["shot"]
                 or (auto and time.time() - last >= args.auto))
        clicked["shot"] = False
        if shoot:
            last = time.time()
            path = save_photo(frame, out_dir)
            if path:
                count += 1
                flash_until = time.time() + 0.3
                status = f"SAVED {path.name}"
                print(f"[{count}] saved {path}")
            else:
                status = "ERROR: photo NOT saved - see console"

        if key in (ord("a"), ord("A")):
            auto = not auto
            last = time.time()
        if key in (ord("n"), ord("N")) and isinstance(src, int):
            if not cams:
                cams = list_cameras()
            idxs = [c["index"] for c in cams]
            if len(idxs) > 1:
                cap.release()
                src = idxs[(idxs.index(src) + 1) % len(idxs)] if src in idxs else idxs[0]
                cap = open_camera(src, args.width, args.height)
        if key in (ord("q"), 27):
            break
        # closing the window with the X also quits
        if cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    real = len([p for p in out_dir.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png")])
    print(f"\nDone. {real} photos are really in {out_dir}")
    if SYSTEM == "Windows" and real:
        os.startfile(out_dir)  # open the folder in File Explorer


def save_photo(frame, out_dir):
    """Save a frame and CHECK that the file really exists. Works with any path
    (Cyrillic etc.), because cv2.imwrite silently fails on such paths on Windows."""
    path = out_dir / datetime.now().strftime("img_%Y%m%d_%H%M%S_%f.jpg")
    try:
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            print("ERROR: could not encode the camera frame")
            return None
        with open(path, "wb") as f:
            f.write(buf.tobytes())
    except OSError as e:
        print(f"ERROR saving {path}: {e}")
        return None
    if not path.exists() or path.stat().st_size < 1000:
        print(f"ERROR: {path} was not written correctly")
        return None
    return path


if __name__ == "__main__":
    main()
