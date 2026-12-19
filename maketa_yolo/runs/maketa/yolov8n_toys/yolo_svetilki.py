# -*- coding: utf-8 -*-
"""
Мала улица – YOLO препознавање + улично осветлување на Arduino Uno

Камерата ја гледа макетата, YOLO моделот препознава количка (кола) и пешак,
а програмата праќа до Arduino исти пораки како симулацијата:
    <v1,v2,v3,v4,v5>F0      (вредности 0–255 за D3, D5, D6, D9, D10; F1 = црвена LED на D12)

Правила:
    нема никој                 -> сите 20 %
    кола                       -> светилката над неа + 4 напред = 100 %
    пешак                      -> светилката над него + 1 напред = 70 %
    кола и пешак истовремено   -> предност има колата
    поминати светилки          -> назад на 20 %

Копчиња (во прозорецот на камерата):
    C = калибрација (кликни ги 5-те светилки по ред)
    K = смени камера (вградена / USB)
    + / - = прагот на сигурност нагоре/надолу   S = зачувај слика за ново тренирање
    D = предизвикај дефект      R = поправи дефект
    N = ден / ноќ               Q или Esc = излез

Стартување:
    python yolo_svetilki.py --port COM4
    (моделот се зема автоматски од weights/best.pt; класи: toy_car = кола, figure = пешак)
"""
import argparse
import json
import os
import random
import time

import cv2
import numpy as np
import serial
import serial.tools.list_ports
from ultralytics import YOLO

PINS = [3, 5, 6, 9, 10]
LEVEL_BASE, LEVEL_PED, LEVEL_CAR = 51, 179, 255     # 20 %, 70 %, 100 %
CAR_AHEAD, PED_AHEAD = 4, 1
BURN_TIME = 30          # секунди од предупредување до изгорување
HOLD = 1.0              # колку секунди „се памети“ објект ако YOLO за момент не го види

CAR_WORDS = ("car", "kola", "kolic", "količ", "avto", "auto", "vehicle", "truck", "bus", "toy", "кол", "авто")
PED_WORDS = ("figure", "figur", "person", "ped", "pesak", "pešak", "human", "people", "пешак", "човек")

HERE = os.path.dirname(os.path.abspath(__file__))
def calib_file(cam):
    return os.path.join(HERE, f"svetilki_kalibracija_cam{cam}.json")


def open_cam(i):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(i)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        return None
    for _ in range(5):                 # некои USB камери првите слики ги враќаат празни
        ok, fr = cap.read()
        if ok and fr is not None and fr.mean() > 1:
            return cap
        time.sleep(0.1)
    ok, fr = cap.read()
    if ok and fr is not None:
        return cap
    cap.release()
    return None


def find_cameras(max_n=5):
    found = []
    for i in range(max_n):
        c = open_cam(i)
        if c is not None:
            w, h = int(c.get(cv2.CAP_PROP_FRAME_WIDTH)), int(c.get(cv2.CAP_PROP_FRAME_HEIGHT))
            found.append((i, w, h))
            c.release()
    return found


# ---------------------------------------------------------------- Arduino
def find_port():
    ports = list(serial.tools.list_ports.comports())
    for p in ports:
        d = (p.description or "").lower()
        if any(w in d for w in ("arduino", "ch340", "usb-serial", "usb serial")):
            return p.device
    return ports[0].device if ports else None


class Arduino:
    def __init__(self, port):
        self.s = None
        self.port = port
        self.last, self.t = "", 0.0
        if not port:
            print("⚠️  Не најдов Arduino. Програмата работи само на екран.")
            return
        try:
            self.s = serial.Serial(port, 115200, timeout=0)
            print(f"🔌 Поврзувам на {port} ... (Arduino се рестартира, 2 s)")
            time.sleep(2.2)
            print("✅ Arduino е поврзан.")
        except Exception as e:
            print(f"❌ Не можам да го отворам {port}: {e}")
            print("   Затвори го VS Code Serial Monitor / симулацијата во Chrome и пробај пак.")
            self.s = None

    def send(self, vals, red, force=False):
        if not self.s:
            return
        msg = "<" + ",".join(str(int(round(v))) for v in vals) + ">F" + ("1" if red else "0") + "\n"
        now = time.time()
        if not force and msg == self.last and now - self.t < 1.0:
            return
        if not force and now - self.t < 0.03:
            return
        try:
            self.s.write(msg.encode())
            self.last, self.t = msg, now
        except Exception as e:
            print(f"❌ Врската со Arduino прекина: {e}")
            self.s = None

    def close(self):
        if self.s:
            self.send([0] * len(PINS), False, force=True)
            time.sleep(0.05)
            self.s.close()


# ---------------------------------------------------------------- Калибрација
def calibrate(cap, flip, cam):
    pts = []
    win = "Kalibracija"

    def on_mouse(ev, x, y, flags, param):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(PINS):
            pts.append((x, y))

    cv2.namedWindow(win)
    cv2.setMouseCallback(win, on_mouse)
    print("🎯 Калибрација: кликни на секоја светилка по ред (1 = D3 ... 5 = D10).")
    while True:
        ok, fr = cap.read()
        if not ok:
            continue
        if flip:
            fr = cv2.flip(fr, 1)
        for i, p in enumerate(pts):
            cv2.circle(fr, p, 12, (0, 220, 255), 3)
            cv2.putText(fr, f"{i+1} D{PINS[i]}", (p[0] + 14, p[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2)
        if len(pts) < len(PINS):
            msg = f"Klikni na svetilka {len(pts)+1} od {len(PINS)} (D{PINS[len(pts)]})   Backspace = odnovo   Esc = otkazi"
        else:
            msg = "ENTER = zacuvaj    Backspace = odnovo"
        cv2.rectangle(fr, (0, 0), (fr.shape[1], 36), (0, 0, 0), -1)
        cv2.putText(fr, msg, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.imshow(win, fr)
        k = cv2.waitKey(30) & 0xFF
        if k == 8:
            pts.clear()
        elif k in (13, 10) and len(pts) == len(PINS):
            break
        elif k == 27:
            cv2.destroyWindow(win)
            return None
    cv2.destroyWindow(win)
    with open(calib_file(cam), "w") as f:
        json.dump(pts, f)
    print(f"💾 Калибрацијата е зачувана во {calib_file(cam)}")
    return pts


# ---------------------------------------------------------------- Помошни
def kind_of(name, n_classes, car_cls, ped_cls):
    n = name.lower()
    if car_cls and n in car_cls:
        return "car"
    if ped_cls and n in ped_cls:
        return "ped"
    if car_cls or ped_cls:
        return None
    if any(w in n for w in CAR_WORDS):
        return "car"
    if any(w in n for w in PED_WORDS):
        return "ped"
    if n_classes == 1:            # модел со само една класа -> тоа е количката
        return "car"
    return None


class Road:
    """Оска на улицата: од светилка 1 до светилка 5. Секој објект се проектира на неа."""
    def __init__(self, pts):
        self.pts = [np.array(p, float) for p in pts]
        a, b = self.pts[0], self.pts[-1]
        self.o = a
        self.u = (b - a) / max(1e-6, np.linalg.norm(b - a))
        self.lamp_t = [self.t(p) for p in self.pts]
        self.spacing = max(1.0, abs(self.lamp_t[-1] - self.lamp_t[0]) / (len(pts) - 1))

    def t(self, p):
        return float(np.dot(np.array(p, float) - self.o, self.u))


def light_ahead(road, t_obj, direction, ahead, level, targets):
    n = len(targets)
    margin = 0.35 * road.spacing           # колку по поминувањето светилката уште свети
    if direction == 0:                      # насоката уште не е позната -> околу објектот
        near = min(range(n), key=lambda i: abs(road.lamp_t[i] - t_obj))
        for i in range(n):
            if abs(i - near) <= ahead:
                targets[i] = max(targets[i], level)
        return
    idx = [i for i in range(n) if (road.lamp_t[i] - t_obj) * direction > -margin]
    idx.sort(key=lambda i: (road.lamp_t[i] - t_obj) * direction)
    for i in idx[: ahead + 1]:
        targets[i] = max(targets[i], level)


# ---------------------------------------------------------------- Главна програма
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.join(HERE, "weights", "best.pt"), help="патека до тренираниот YOLO модел (.pt)")
    ap.add_argument("--cam", type=int, default=None, help="број на камера (празно = автоматски USB камера)")
    ap.add_argument("--port", default=None, help="COM порт на Arduino, на пр. COM4 (празно = автоматски)")
    ap.add_argument("--conf", type=float, default=0.4, help="минимална сигурност на детекција (0–1)")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--flip", action="store_true", help="огледално преврти ја сликата")
    ap.add_argument("--car", default="", help="имиња на класи за кола, одделени со запирка")
    ap.add_argument("--ped", default="", help="имиња на класи за пешак, одделени со запирка")
    args = ap.parse_args()

    car_cls = {c.strip().lower() for c in args.car.split(",") if c.strip()}
    ped_cls = {c.strip().lower() for c in args.ped.split(",") if c.strip()}

    print(f"🧠 Вчитувам модел: {args.model}")
    model = YOLO(args.model)
    names = model.names
    print("   Класи во моделот:")
    for i, nm in names.items():
        k = kind_of(nm, len(names), car_cls, ped_cls)
        print(f"     {i}: {nm:<15} -> {'КОЛА' if k == 'car' else 'ПЕШАК' if k == 'ped' else '(се игнорира)'}")

    port = args.port or find_port()
    ard = Arduino(port)

    print("📷 Барам камери ...")
    cams = find_cameras()
    if not cams:
        print("❌ Не најдов ниту една камера. Провери дали USB камерата е вклучена.")
        return
    for i, w, h in cams:
        print(f"     камера {i}: {w}x{h}" + ("   (најверојатно вградена во лаптопот)" if i == 0 and len(cams) > 1 else ""))
    cam_ids = [c[0] for c in cams]
    if args.cam is not None and args.cam in cam_ids:
        cam = args.cam
    else:
        if args.cam is not None:
            print(f"⚠️  Камера {args.cam} не постои.")
        cam = cam_ids[1] if len(cam_ids) > 1 else cam_ids[0]   # USB камерата е обично втората
    cap = open_cam(cam)
    print(f"✅ Користам камера {cam}. Со K се менува камерата.")

    def load_road(cam):
        f = calib_file(cam)
        if os.path.exists(f):
            with open(f) as fh:
                p = [tuple(x) for x in json.load(fh)]
            if len(p) == len(PINS):
                return Road(p)
        p = calibrate(cap, args.flip, cam)
        return Road(p) if p else None

    road = load_road(cam)
    if road is None:
        return

    n = len(PINS)
    level = [0.0] * n
    fault = [0] * n            # 0 исправна, 1 предупредување (трепка), 2 изгорена
    fault_t = [0.0] * n
    flick = [1.0] * n
    flick_t = [0.0] * n
    night = True
    objs = {}                  # id -> {kind, t, dir, seen, hist, box, name, conf}
    alert, alert_until = "", 0.0
    prev = time.time()
    fps = 0.0

    def notify(text_mk, text_lat):
        nonlocal alert, alert_until
        print(text_mk)
        alert, alert_until = text_lat, time.time() + 6

    win = "Mala ulica - YOLO + Arduino"
    conf_thr = args.conf
    save_dir = os.path.join(HERE, "novi_sliki")
    use_track = True
    print("▶️  Работи. Копчиња: C калибрација · D дефект · R поправка · N ден/ноќ · Q излез")

    while True:
        ok, frame = cap.read() if cap is not None else (False, None)
        if not ok:
            cv2.waitKey(30)
            continue
        if args.flip:
            frame = cv2.flip(frame, 1)
        clean_raw = frame.copy()
        now = time.time()
        dt = min(0.2, now - prev)
        prev = now
        fps = 0.9 * fps + 0.1 * (1.0 / max(dt, 1e-3))

        # ---- YOLO + следење
        if use_track:
            try:
                res = model.track(frame, persist=True, conf=0.08, imgsz=args.imgsz, verbose=False)[0]
            except Exception as e:
                print(f"⚠️  Следењето не работи ({e}). Продолжувам без него.")
                use_track = False
        if not use_track:
            res = model.predict(frame, conf=0.08, imgsz=args.imgsz, verbose=False)[0]
        weak = []
        best = 0.0
        if res.boxes is not None:
            for j, b in enumerate(res.boxes):
                nm = names[int(b.cls)]
                k = kind_of(nm, len(names), car_cls, ped_cls)
                if not k:
                    continue
                cf = float(b.conf)
                best = max(best, cf)
                if cf < conf_thr:            # под прагот: само се црта сиво, не пали светилки
                    weak.append(([int(v) for v in b.xyxy[0]], nm, cf))
                    continue
                x1, y1, x2, y2 = [float(v) for v in b.xyxy[0]]
                c = ((x1 + x2) / 2, (y1 + y2) / 2)
                tid = int(b.id) if b.id is not None else f"x{j}"
                o = objs.setdefault(tid, {"dir": 0, "hist": []})
                o.update(kind=k, t=road.t(c), seen=now, box=(int(x1), int(y1), int(x2), int(y2)),
                         name=nm, conf=float(b.conf))
                o["hist"].append((now, o["t"]))
                o["hist"] = [h for h in o["hist"] if now - h[0] < 0.8]
                dt_old = o["hist"][0]
                move = o["t"] - dt_old[1]
                if abs(move) > 0.15 * road.spacing:          # доволно движење за насока
                    o["dir"] = 1 if move > 0 else -1
        objs = {k: o for k, o in objs.items() if now - o["seen"] < HOLD}

        # ---- целни вредности
        targets = [LEVEL_BASE if night else 0] * n
        if night:
            for o in objs.values():
                if o["kind"] == "ped":
                    light_ahead(road, o["t"], o["dir"], PED_AHEAD, LEVEL_PED, targets)
            for o in objs.values():
                if o["kind"] == "car":
                    light_ahead(road, o["t"], o["dir"], CAR_AHEAD, LEVEL_CAR, targets)

        # ---- мазно палење/гаснење + дефекти
        out = [0.0] * n
        for i in range(n):
            k = 8 if targets[i] > level[i] else 3
            level[i] += (targets[i] - level[i]) * min(1.0, dt * k)
            if fault[i] == 1:
                fault_t[i] += dt
                flick_t[i] -= dt
                if flick_t[i] <= 0:
                    flick[i] = 0.1 + random.random() * 0.3 if random.random() < 0.35 else 1.0
                    flick_t[i] = (0.05 + random.random() * 0.12) if flick[i] < 1 else (0.1 + random.random() * 0.5)
                if fault_t[i] >= BURN_TIME:
                    fault[i] = 2
                    notify(f"❌ Светилка {i+1} (D{PINS[i]}) ИЗГОРЕ! Притисни R за поправка.",
                           f"Svetilka {i+1} (D{PINS[i]}) IZGORE! Pritisni R.")
            out[i] = 0 if fault[i] == 2 else level[i] * flick[i] if fault[i] == 1 else level[i]

        red = any(fault)
        ard.send(out, red)

        # ---- цртање
        for (x1, y1, x2, y2), nm, cf in weak:
            cv2.rectangle(frame, (x1, y1), (x2, y2), (150, 150, 150), 1)
            cv2.putText(frame, f"{nm}? {cf:.2f}", (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (170, 170, 170), 1)
        for o in objs.values():
            x1, y1, x2, y2 = o["box"]
            col = (60, 220, 60) if o["kind"] == "car" else (255, 200, 0)
            arrow = {1: " ->", -1: " <-", 0: ""}[o["dir"]]
            cv2.rectangle(frame, (x1, y1), (x2, y2), col, 2)
            cv2.putText(frame, f"{o['name']} {o['conf']:.2f}{arrow}", (x1, max(18, y1 - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
        for i, p in enumerate(road.pts):
            p = (int(p[0]), int(p[1]))
            a = out[i] / 255
            cv2.circle(frame, p, 16, (int(60 + 120 * a), int(60 + 195 * a), int(60 + 195 * a)), -1)
            ring = (0, 165, 255) if fault[i] == 1 else (0, 0, 255) if fault[i] == 2 else (200, 200, 200)
            cv2.circle(frame, p, 16, ring, 2)
            cv2.putText(frame, f"{i+1} D{PINS[i]} {int(out[i])}", (p[0] - 40, p[1] + 36),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)
            if fault[i]:
                cv2.putText(frame, "!" if fault[i] == 1 else "X", (p[0] - 6, p[1] - 22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, ring, 3)

        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 34), (0, 0, 0), -1)
        ard_txt = f"Arduino {ard.port} OK" if ard.s else "Arduino: NE E POVRZAN"
        cv2.putText(frame, f"{ard_txt} | {'NOK' if night else 'DEN'} | FPS {fps:4.1f} | K kamera  C kalib  D defekt  R popravi  N den/nok  Q izlez",
                    (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.rectangle(frame, (0, 34), (w, 62), (40, 40, 40), -1)
        cv2.putText(frame, f"Prag (conf): {conf_thr:.2f}  [+ / -]   Najvisoka sigurnost sega: {best:.2f}   imgsz {args.imgsz}   S = zacuvaj slika",
                    (10, 54), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255) if best >= conf_thr else (0, 140, 255), 2)
        if red:
            cv2.circle(frame, (w - 24, 90), 12, (0, 0, 255), -1)
            cv2.putText(frame, "DEFEKT", (w - 110, 96), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)
        if alert and now < alert_until:
            cv2.rectangle(frame, (0, h - 40), (w, h), (0, 0, 140), -1)
            cv2.putText(frame, alert, (10, h - 13), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow(win, frame)
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("c"), ord("C")):
            new = calibrate(cap, args.flip, cam)
            if new:
                road = Road(new)
        elif key in (ord("k"), ord("K")) and len(cam_ids) > 1:
            cap.release()
            cam = cam_ids[(cam_ids.index(cam) + 1) % len(cam_ids)]
            cap = open_cam(cam)
            print(f"📷 Сменета камера: {cam}")
            objs = {}
            new_road = load_road(cam)
            if new_road:
                road = new_road
        elif key in (ord("+"), ord("=")):
            conf_thr = min(0.95, conf_thr + 0.05)
        elif key in (ord("-"), ord("_")):
            conf_thr = max(0.05, conf_thr - 0.05)
        elif key in (ord("s"), ord("S")):
            os.makedirs(save_dir, exist_ok=True)
            fn = os.path.join(save_dir, time.strftime("maketa_%Y%m%d_%H%M%S.jpg"))
            cv2.imwrite(fn, clean_raw)
            print(f"📸 Зачувана слика: {fn}")
        elif key in (ord("n"), ord("N")):
            night = not night
        elif key in (ord("d"), ord("D")):
            ok_i = [i for i in range(n) if fault[i] == 0]
            if ok_i:
                i = random.choice(ok_i)
                fault[i], fault_t[i], flick_t[i] = 1, 0.0, 0.0
                notify(f"⚠️ Светилка {i+1} (D{PINS[i]}): наскоро ќе има дефект (~{BURN_TIME} s). Притисни R.",
                       f"Svetilka {i+1} (D{PINS[i]}): naskoro defekt (~{BURN_TIME}s). Pritisni R.")
        elif key in (ord("r"), ord("R")):
            bad = [str(i + 1) for i in range(n) if fault[i]]
            if bad:
                for i in range(n):
                    fault[i], fault_t[i], flick[i] = 0, 0.0, 1.0
                notify(f"🔧 Дефектот е саниран – светилка {', '.join(bad)} работи нормално.",
                       f"Defektot e saniran - svetilka {', '.join(bad)} raboti.")

    ard.close()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
