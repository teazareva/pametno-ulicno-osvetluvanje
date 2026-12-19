"""
virtual_maketa.py — ВИРТУЕЛНА МАКЕТА (без камера, без Arduino, без LED)
=======================================================================
Анимирана улица на екранот: колички и пешаци се движат, а светилките
реагираат по ИСТИТЕ правила како вистинскиот систем (light_logic.py).
Исто така работат: LoRa пораки, проверка на дефекти и бројач на потрошувачка.

Ова е резервно демо за хакатонот – ако камерата/детекцијата/светлото во
салата не соработуваат, жирито сепак го гледа целиот систем.

Мерки: прозорецот 1200 x 800 px = макета 150 x 100 cm  (8 px = 1 cm)
       светилки на 5, 25, 45 ... 145 cm  (на секои 20 cm = 40 m во 1:200)

Копчиња:
  V = пушти возило        P = пушти пешак
  A = автоматски сообраќај вклучи/исклучи
  F = внеси дефект        R = поправи ги сите
  Q / ESC = излез

Стартување:  python virtual_maketa.py
"""
import random
import time

import cv2
import numpy as np

from fault_model import FAULTS, FAULTS_SHORT, RATED_POWER_W, TelemetrySimulator, load_model, predict_fault
from light_logic import BASE_LEVEL, NUM_LAMPS, LightController
from lora_sim import LoRaSimulator

# ---------------- ПОДЕСУВАЊА ----------------
W, H = 1200, 800               # големина на прозорецот
PX_PER_CM = 8                  # 1200 px / 150 cm
LAMP_Y = 300                   # каде стојат столбовите (горен тротоар)
ROAD_TOP, ROAD_BOTTOM = 320, 480
LANE_RIGHT_Y, LANE_LEFT_Y = 360, 440      # лента надесно / лента налево
SIDEWALK_TOP_Y, SIDEWALK_BOTTOM_Y = 300, 505

CAR_SPEED_PX = (110, 160)      # px/s (забрзано за демо)
PED_SPEED_PX = (25, 40)        # px/s (забрзано за демо)
AUTO_CAR_PER_S = 0.12          # колку често се појавува возило во автоматски режим
AUTO_PED_PER_S = 0.10
FAULT_CHECK_EVERY_S = 3


def lamp_x(i):
    """Позиција на светилка i во пиксели."""
    return int((5 + 20 * i) * PX_PER_CM)


def x_to_lamp(x):
    """Пиксел -> најблиска светилка (исто како во main_camera.py)."""
    lamp = round((x / PX_PER_CM - 5) / 20)
    return max(0, min(NUM_LAMPS - 1, lamp))


class MovingObject:
    """Возило или пешак што се движи хоризонтално."""
    def __init__(self, kind):
        self.kind = kind                                   # "car" или "ped"
        self.direction = random.choice([1, -1])            # +1 надесно, -1 налево
        self.x = -40 if self.direction == 1 else W + 40
        if kind == "car":
            self.speed = random.uniform(*CAR_SPEED_PX)
            self.y = LANE_RIGHT_Y if self.direction == 1 else LANE_LEFT_Y
            self.color = random.choice([(60, 60, 220), (220, 120, 40), (40, 180, 60), (200, 200, 200)])
        else:
            self.speed = random.uniform(*PED_SPEED_PX)
            self.y = random.choice([SIDEWALK_TOP_Y, SIDEWALK_BOTTOM_Y]) + random.randint(-6, 6)
            self.color = (80, 230, 80)

    def move(self, dt):
        self.x += self.direction * self.speed * dt

    def on_street(self):
        return 0 <= self.x <= W

    def gone(self):
        return self.x < -60 or self.x > W + 60


def draw_background():
    """Статична позадина – се црта само еднаш."""
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (25, 30, 25)                                        # трева/темнина
    cv2.rectangle(img, (0, SIDEWALK_TOP_Y - 25), (W, ROAD_TOP), (70, 70, 70), -1)        # горен тротоар
    cv2.rectangle(img, (0, ROAD_BOTTOM), (W, SIDEWALK_BOTTOM_Y + 25), (70, 70, 70), -1)  # долен тротоар
    cv2.rectangle(img, (0, ROAD_TOP), (W, ROAD_BOTTOM), (45, 45, 45), -1)                # коловоз
    for x in range(0, W, 60):                                                            # испрекината линија
        cv2.line(img, (x, 400), (x + 30, 400), (200, 200, 200), 2)
    cv2.rectangle(img, (0, 560), (W, H), (15, 15, 15), -1)                               # панел долу
    return img


def draw_scene(base, objects, levels, statuses):
    frame = base.copy()

    # 1) Светлина на патот: секоја светилка прави „дамка“ според интензитетот
    glow = np.zeros_like(frame)
    for i, lvl in enumerate(levels):
        k = lvl / 100 * (0 if statuses[i] == 4 else 1)        # изгорена светилка не свети
        for r, a in ((110, 0.3), (70, 0.4), (40, 0.5)):
            cv2.circle(glow, (lamp_x(i), 400), r, (int(60 * k * a), int(170 * k * a), int(230 * k * a)), -1,
                       lineType=cv2.LINE_AA)
    small = cv2.resize(glow, (W // 4, H // 4))                     # мек сјај: заматување на мала слика
    glow = cv2.resize(cv2.GaussianBlur(small, (0, 0), 6), (W, H))
    frame = cv2.add(frame, glow)

    # 2) Возила и пешаци
    for o in objects:
        x, y = int(o.x), int(o.y)
        if o.kind == "car":
            cv2.rectangle(frame, (x - 26, y - 13), (x + 26, y + 13), o.color, -1)
            fx = x + 26 * o.direction                                   # предни светла
            cv2.circle(frame, (fx, y - 8), 3, (200, 255, 255), -1)
            cv2.circle(frame, (fx, y + 8), 3, (200, 255, 255), -1)
        else:
            cv2.circle(frame, (x, y), 7, o.color, -1, lineType=cv2.LINE_AA)

    # 3) Столбови + сијалици
    for i, (lvl, st) in enumerate(zip(levels, statuses)):
        x = lamp_x(i)
        k = lvl / 100
        cv2.line(frame, (x, LAMP_Y - 30), (x, LAMP_Y), (150, 150, 150), 3)
        cv2.circle(frame, (x, LAMP_Y - 32), 11, (0, int(255 * k), int(255 * k)), -1, lineType=cv2.LINE_AA)
        cv2.putText(frame, f"#{i} {lvl}%", (x - 32, LAMP_Y - 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (255, 255, 255), 1, cv2.LINE_AA)
        if st != 0:
            cv2.line(frame, (x - 12, LAMP_Y - 44), (x + 12, LAMP_Y - 20), (0, 0, 255), 3)
            cv2.line(frame, (x + 12, LAMP_Y - 44), (x - 12, LAMP_Y - 20), (0, 0, 255), 3)
            cv2.putText(frame, FAULTS_SHORT[st], (x - 50, LAMP_Y - 75), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (0, 0, 255), 2, cv2.LINE_AA)
    return frame


def put_lines(frame, lines, x=15, y=595, color=(255, 255, 255)):
    for i, t in enumerate(lines):
        cv2.putText(frame, t, (x, y + i * 30), cv2.FONT_HERSHEY_SIMPLEX, 0.62, color, 1, cv2.LINE_AA)


def main():
    controller = LightController()
    lora = LoRaSimulator()
    fault_clf = load_model()
    telemetry = TelemetrySimulator(NUM_LAMPS)
    base = draw_background()

    objects = []
    auto = True
    levels = [BASE_LEVEL] * NUM_LAMPS
    last_levels = None
    statuses = [0] * NUM_LAMPS
    smart_wh = old_wh = 0.0
    last_fault_check = 0.0
    prev = time.time()

    print("Виртуелна макета: V=возило, P=пешак, A=авто, F=дефект, R=поправи, Q=излез")

    while True:
        now = time.time()
        dt = min(now - prev, 0.1)
        prev = now

        # --- Автоматски сообраќај ---
        if auto:
            if random.random() < AUTO_CAR_PER_S * dt:
                objects.append(MovingObject("car"))
            if random.random() < AUTO_PED_PER_S * dt:
                objects.append(MovingObject("ped"))

        # --- Движење ---
        for o in objects:
            o.move(dt)
        objects = [o for o in objects if not o.gone()]

        # --- „Детекција“: исто како од камерата -> (светилка, насока) ---
        vehicles = [(x_to_lamp(o.x), o.direction) for o in objects if o.kind == "car" and o.on_street()]
        pedestrians = [(x_to_lamp(o.x), o.direction) for o in objects if o.kind == "ped" and o.on_street()]

        # --- Правила (light_logic.py) ---
        levels = controller.update(now, vehicles, pedestrians)
        if levels != last_levels:
            lora.send_commands(last_levels, levels)
            last_levels = list(levels)

        # --- Дефекти ---
        if now - last_fault_check > FAULT_CHECK_EVERY_S:
            for i in range(NUM_LAMPS):
                reading = telemetry.read(i, levels[i])
                fault_id, conf = predict_fault(fault_clf, reading)
                if fault_id != statuses[i]:
                    if fault_id != 0:
                        print(f"!!! ДЕФЕКТ на светилка {i}: {FAULTS[fault_id]} ({conf:.0%})")
                    lora.send_telemetry(i, reading, fault_id)
                statuses[i] = fault_id
            last_fault_check = now

        # --- Потрошувачка ---
        smart_wh += sum(levels) / 100 * RATED_POWER_W * dt / 3600
        old_wh += NUM_LAMPS * RATED_POWER_W * dt / 3600
        saving = (1 - smart_wh / old_wh) * 100 if old_wh > 0 else 0

        # --- Цртање ---
        frame = draw_scene(base, objects, levels, statuses)
        cv2.putText(frame, "VIRTUELNA MAKETA 1:200  |  150 x 100 cm  |  svetilki na 20 cm (40 m)",
                    (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(frame, "Bez detekcija = 20%   Peshak = 70% (+1 napred)   Vozilo = 100% (+5 napred = 200 m)",
                    (15, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 220, 255), 1, cv2.LINE_AA)
        faults_now = [f"#{i}:{FAULTS_SHORT[s]}" for i, s in enumerate(statuses) if s != 0]
        put_lines(frame, [
            f"Vozila: {len(vehicles)}   Peshaci: {len(pedestrians)}   Avtomatski soobrakjaj: {'DA' if auto else 'NE'}",
            f"Energija (8 x {RATED_POWER_W} W):  pameten {smart_wh:.2f} Wh  |  star {old_wh:.2f} Wh  |  ZASHTEDA {saving:.1f}%",
            f"LoRa: {lora.packets_sent} paketi, {lora.bytes_sent} B   posledna: {lora.last_message[:70]}",
            f"Defekti: {', '.join(faults_now) if faults_now else 'nema - site svetilki OK'}",
            "V=vozilo  P=peshak  A=avto  F=defekt  R=popravi  Q=izlez",
        ])
        cv2.imshow("Virtuelna maketa - pametno osvetluvanje", frame)

        key = cv2.waitKey(16) & 0xFF            # ~60 слики во секунда
        if key in (ord("q"), 27):
            break
        elif key == ord("v"):
            objects.append(MovingObject("car"))
        elif key == ord("p"):
            objects.append(MovingObject("ped"))
        elif key == ord("a"):
            auto = not auto
        elif key == ord("f"):
            telemetry.inject_random_fault()
        elif key == ord("r"):
            telemetry.repair_all()

    cv2.destroyAllWindows()
    print(f"\nКрај. Паметен: {smart_wh:.2f} Wh, стар: {old_wh:.2f} Wh, заштеда {saving:.1f} %")


if __name__ == "__main__":
    main()
