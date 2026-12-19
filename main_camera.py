"""
main_camera.py — ГЛАВНА ПРОГРАМА: USB камера + YOLOv8n + Arduino
=================================================================
Што прави:
  1. Чита слика од USB камерата што ја гледа целата макета
  2. YOLOv8n ги наоѓа возилата (car, motorcycle, bus, truck) и пешаците (person, bicycle)
  3. Ја пресметува позицијата -> над која светилка е објектот и во која насока оди
  4. light_logic.py одлучува: 100 % (возило), 70 % (пешак), 20 % (празно)
  5. Ги праќа интензитетите до Arduino преку USB (Serial) -> LED диодите светат
  6. Симулира LoRaWAN пораки (што би се пратило во вистинската мрежа)
  7. На секои 3 s ја проверува „здравствената состојба“ на секоја светилка (ML модел)
  8. Брои потрошувачка: стар систем vs паметен систем, во живо

ПРИВАТНОСТ (важно!):
  * Користиме само детекција на ОБЈЕКТИ (возило / човек) – НЕМА препознавање лица.
  * Сликите и видеото НЕ СЕ ЗАЧУВУВААТ – секоја слика се обработува во меморија
    и веднаш се брише (нема cv2.imwrite, нема VideoWriter, YOLO save=False).
  * Луѓето дополнително се заматуваат (blur) на екранот.

Копчиња:  Q / ESC = излез,  F = внеси дефект (демо),  R = поправи ги сите
Стартување:  python main_camera.py
"""
import time

import cv2
from ultralytics import YOLO

from fault_model import FAULTS, FAULTS_SHORT, RATED_POWER_W, TelemetrySimulator, load_model, predict_fault
from light_logic import BASE_LEVEL, NUM_LAMPS, LightController
from lora_sim import LoRaSimulator

# ======================= ПОДЕСУВАЊА =======================
CAMERA_INDEX = 0            # 0 = прва USB камера (пробај 1 ако не работи)
SERIAL_PORT = "COM3"        # Windows: "COM3"... | Linux: "/dev/ttyACM0" | Mac: "/dev/cu.usbmodem..."
BAUD_RATE = 115200
CONFIDENCE = 0.30           # помал праг = полесно ги фаќа малите колички на макетата

# Макета: 150 cm, светилки на секои 20 cm (40 m / 200), првата на 5 cm од работ
MAKETA_LENGTH_CM = 150
LAMP_SPACING_CM = 20
FIRST_LAMP_CM = 5

# Каде е улицата на сликата (дел од ширината 0.0 – 1.0).
# Наместете ги така што левиот/десниот крај на макетата да се совпаѓа со сликата.
STREET_X0 = 0.03
STREET_X1 = 0.97

MIN_MOVE_PX = 15            # колку пиксели мора да се помести објектот за да знаеме насока
FAULT_CHECK_EVERY_S = 3     # на колку секунди ја проверуваме состојбата на светилките
PRIVACY_BLUR = True         # заматување на луѓето на екранот

# COCO класи што ги користи YOLOv8n
VEHICLE_CLASSES = {2: "AVTOMOBIL", 3: "MOTOR", 5: "AVTOBUS", 7: "KAMION"}
PED_CLASSES = {0: "PESHAK", 1: "VELOSIPED"}
# ==========================================================


def connect_arduino():
    """Се обидува да се поврзе со Arduino. Ако не успее -> ДЕМО режим (само екран)."""
    try:
        import serial
        ser = serial.Serial(SERIAL_PORT, BAUD_RATE, timeout=0)
        time.sleep(2)  # Arduino се рестартира кога ќе се отвори портата
        print(f"Arduino поврзан на {SERIAL_PORT}")
        return ser
    except Exception as e:
        print(f"Arduino не е пронајден ({e}) -> ДЕМО режим, светилките се само на екран")
        return None


def send_to_arduino(ser, levels):
    """Праќа линија од типот: L,100,100,20,20,70,70,20,20"""
    if ser is not None:
        ser.write(("L," + ",".join(str(l) for l in levels) + "\n").encode())


def pixel_to_lamp(cx, frame_width):
    """Пиксел (x) -> сантиметри на макетата -> број на најблиската светилка."""
    x0, x1 = STREET_X0 * frame_width, STREET_X1 * frame_width
    cm = (cx - x0) / (x1 - x0) * MAKETA_LENGTH_CM
    lamp = round((cm - FIRST_LAMP_CM) / LAMP_SPACING_CM)
    return max(0, min(NUM_LAMPS - 1, lamp))


def lamp_to_pixel(i, frame_width):
    """Обратно: каде на сликата да ја нацртаме светилката i."""
    x0, x1 = STREET_X0 * frame_width, STREET_X1 * frame_width
    return int(x0 + (FIRST_LAMP_CM + i * LAMP_SPACING_CM) / MAKETA_LENGTH_CM * (x1 - x0))


# Паметиме каде првпат сме го виделе секој објект (по ID од tracker-от)
first_x = {}
known_dir = {}


def estimate_direction(track_id, cx):
    """+1 = оди надесно, -1 = оди налево, 0 = уште не знаеме / стои."""
    if track_id < 0:
        return 0
    if track_id not in first_x:
        first_x[track_id] = cx
    dx = cx - first_x[track_id]
    if abs(dx) > MIN_MOVE_PX:
        known_dir[track_id] = 1 if dx > 0 else -1
    return known_dir.get(track_id, 0)


def draw_lamps(frame, levels, statuses):
    """Црта ги светилките долу на сликата: колку посветла -> поголем интензитет."""
    h, w = frame.shape[:2]
    y = h - 45
    for i, (lvl, st) in enumerate(zip(levels, statuses)):
        x = lamp_to_pixel(i, w)
        k = lvl / 100
        cv2.circle(frame, (x, y), 18, (0, int(255 * k), int(255 * k)), -1)   # жолта боја по интензитет
        cv2.circle(frame, (x, y), 18, (255, 255, 255), 1)
        cv2.putText(frame, f"{lvl}%", (x - 18, y + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(frame, f"#{i}", (x - 10, y - 25), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)
        if st != 0:   # дефект -> црвен крст и име на дефектот
            cv2.line(frame, (x - 14, y - 14), (x + 14, y + 14), (0, 0, 255), 3)
            cv2.line(frame, (x + 14, y - 14), (x - 14, y + 14), (0, 0, 255), 3)
            cv2.putText(frame, FAULTS_SHORT[st], (x - 45, y - 45), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 255), 2)


def put_text_box(frame, lines, x=10, y=25):
    for i, t in enumerate(lines):
        yy = y + i * 24
        cv2.putText(frame, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 4)
        cv2.putText(frame, t, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    # --- 1. Вчитување на сè ---
    model = YOLO("yolov8n.pt")          # се симнува автоматски првиот пат (~6 MB)
    fault_clf = load_model()            # ML модел за дефекти (fault_model.pkl)
    telemetry = TelemetrySimulator(NUM_LAMPS)
    controller = LightController()
    lora = LoRaSimulator()
    ser = connect_arduino()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    if not cap.isOpened():
        print("Камерата не може да се отвори. Пробај CAMERA_INDEX = 1")
        return

    last_levels = None
    last_send = 0.0
    last_fault_check = 0.0
    statuses = [0] * NUM_LAMPS                  # 0 = нормално за секоја светилка
    smart_wh = old_wh = 0.0                     # потрошувачка (реално еквивалентно, 100 W/светилка)
    prev_t = time.time()
    levels = [BASE_LEVEL] * NUM_LAMPS

    print("Системот работи. Q = излез, F = внеси дефект, R = поправи")

    while True:
        ok, frame = cap.read()                  # сликата е САМО во меморија
        if not ok:
            print("Нема слика од камерата"); break
        now = time.time()
        h, w = frame.shape[:2]

        # --- 2. YOLOv8n детекција + следење (tracking) ---
        results = model.track(frame, persist=True, conf=CONFIDENCE, verbose=False, save=False,
                              classes=list(VEHICLE_CLASSES) + list(PED_CLASSES))
        vehicles, pedestrians = [], []

        for box in results[0].boxes:
            cls = int(box.cls[0])
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            cx = (x1 + x2) // 2
            track_id = int(box.id[0]) if box.id is not None else -1

            direction = estimate_direction(track_id, cx)
            lamp = pixel_to_lamp(cx, w)

            if cls in VEHICLE_CLASSES:
                vehicles.append((lamp, direction))
                label, color = VEHICLE_CLASSES[cls], (0, 200, 255)
            else:
                pedestrians.append((lamp, direction))
                label, color = PED_CLASSES[cls], (0, 255, 0)
                if PRIVACY_BLUR and cls == 0:        # заматување на човекот (приватност)
                    roi = frame[max(y1, 0):y2, max(x1, 0):x2]
                    if roi.size:
                        frame[max(y1, 0):y2, max(x1, 0):x2] = cv2.GaussianBlur(roi, (31, 31), 0)

            arrow = {1: "->", -1: "<-", 0: "?"}[direction]
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {arrow} L{lamp}", (x1, y1 - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # --- 3. Одлука за светилките (правилата се во light_logic.py) ---
        levels = controller.update(now, vehicles, pedestrians)

        # --- 4. Праќање до Arduino + LoRa симулација (само кога има промена) ---
        if levels != last_levels or now - last_send > 1.0:   # +„heartbeat“ секоја секунда
            send_to_arduino(ser, levels)
            if levels != last_levels:
                lora.send_commands(last_levels, levels)
            last_levels, last_send = list(levels), now

        # --- 5. Проверка на дефекти (ML модел) ---
        if now - last_fault_check > FAULT_CHECK_EVERY_S:
            for i in range(NUM_LAMPS):
                reading = telemetry.read(i, levels[i])          # напон, W, °C, светлина
                fault_id, conf = predict_fault(fault_clf, reading)
                if fault_id != statuses[i]:                      # промена на состојба
                    if fault_id != 0:
                        print(f"!!! ДЕФЕКТ на светилка {i}: {FAULTS[fault_id]} ({conf:.0%})")
                    else:
                        print(f"Светилка {i} е повторно во ред")
                    lora.send_telemetry(i, reading, fault_id)    # праќаме до општината
                statuses[i] = fault_id
            last_fault_check = now

        # --- 6. Потрошувачка во живо (како да се вистински 100 W светилки) ---
        dt = now - prev_t
        prev_t = now
        smart_wh += sum(levels) / 100 * RATED_POWER_W * dt / 3600
        old_wh += NUM_LAMPS * RATED_POWER_W * dt / 3600
        saving = (1 - smart_wh / old_wh) * 100 if old_wh > 0 else 0

        # --- 7. Приказ на екран (латиница – OpenCV не поддржува кирилица) ---
        draw_lamps(frame, levels, statuses)
        put_text_box(frame, [
            f"Vozila: {len(vehicles)}   Peshaci: {len(pedestrians)}   "
            f"Arduino: {'DA' if ser else 'DEMO'}",
            f"Energija: pameten {smart_wh:.2f} Wh | star {old_wh:.2f} Wh | zashteda {saving:.1f}%",
            f"LoRa paketi: {lora.packets_sent} ({lora.bytes_sent} B)",
            "PRIVATNOST: bez prepoznavanje lica, bez snimanje",
            "Q=izlez  F=defekt  R=popravi",
        ])
        cv2.imshow("Pametno ulicno osvetluvanje - YOLOv8n", frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("f"):
            telemetry.inject_random_fault()
        if key == ord("r"):
            telemetry.repair_all()

    # --- Крај: ослободи камера, врати ги светилките на основно ниво ---
    send_to_arduino(ser, [BASE_LEVEL] * NUM_LAMPS)
    cap.release()
    cv2.destroyAllWindows()
    if ser:
        ser.close()
    print(f"\nКрај. Паметен: {smart_wh:.2f} Wh, стар: {old_wh:.2f} Wh")


if __name__ == "__main__":
    main()
