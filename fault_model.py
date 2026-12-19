"""
fault_model.py — ОТКРИВАЊЕ ДЕФЕКТИ НА СВЕТИЛКИТЕ (машинско учење)
==================================================================
Идеја: не чекаме светилката да се расипе. Додека работи, постојано ја
мериме нејзината состојба:
    интензитет (светлина), напон, потрошувачка, температура
и моделот кажува: дали е НОРМАЛНО или има ДЕФЕКТ и КОЈ дефект.

Моделот е истрениран на СИМУЛИРАНИ податоци (не реални):
  1) генерираме илјадници мерења за нормална работа
  2) генерираме мерења за секој тип дефект
  3) тренираме Random Forest класификатор
  4) го зачувуваме во fault_model.pkl

Стартување (еднаш, пред main_camera.py):
    python fault_model.py
"""
import random

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

MODEL_FILE = "fault_model.pkl"
RATED_POWER_W = 100   # моќност на една реална LED улична светилка (W)

# Типови состојби (индексот е ID на дефектот)
FAULTS = [
    "Нормално",                              # 0
    "Деградација на LED (слаба светлина)",   # 1
    "Дефект на драјвер / нестабилен напон",  # 2
    "Прегревање",                            # 3
    "Изгорена / прекин",                     # 4
    "Зголемена потрошувачка (кус спој)",     # 5
]
# Кратки латинични имиња за приказ на екран (OpenCV не пишува кирилица)
FAULTS_SHORT = ["OK", "LED DEGRAD.", "DRAJVER/NAPON", "PREGREVANJE",
                "IZGORENA", "KUS SPOJ"]


# ---------------- 1. СИМУЛАЦИЈА НА ЕДНО МЕРЕЊЕ ----------------
def simulate_reading(set_level, fault_id, rng=np.random):
    """Генерира едно мерење за светилка со зададен интензитет и тип дефект."""
    ambient = rng.uniform(-5, 30)                         # надворешна температура
    light = set_level * rng.normal(1, 0.03)               # измерена светлина (%)
    voltage = rng.normal(230, 3)                          # мрежен напон (V)
    power = RATED_POWER_W * set_level / 100 * rng.normal(1, 0.04) + 2  # W (+2 W драјвер)
    temp = ambient + 0.35 * power * rng.normal(1, 0.1)    # загревање од потрошувачка

    if fault_id == 1:      # Деградација: истата струја, ама помалку светлина
        light *= rng.uniform(0.45, 0.75)
        temp += rng.uniform(2, 8)
    elif fault_id == 2:    # Драјвер: напонот бега, светлината паѓа
        voltage = rng.uniform(170, 200) if rng.rand() < 0.5 else rng.uniform(250, 270)
        light *= rng.uniform(0.6, 0.9)
        power *= rng.uniform(0.7, 0.9)
    elif fault_id == 3:    # Прегревање: температурата е многу висока
        temp += rng.uniform(40, 60)
        light *= rng.uniform(0.85, 0.97)
    elif fault_id == 4:    # Изгорена: нема светлина, нема потрошувачка
        light = rng.uniform(0, 2)
        power = rng.uniform(0, 2)
        temp = ambient + rng.uniform(0, 2)
    elif fault_id == 5:    # Кус спој / протекување: троши многу повеќе
        power *= rng.uniform(1.35, 1.9)
        temp += rng.uniform(8, 20)

    return dict(set_level=set_level, light=max(light, 0.0), voltage=voltage,
                power=max(power, 0.0), temp=temp)


def to_features(r):
    """Ги претвора мерењата во броеви за моделот (+ корисни односи)."""
    expected_power = RATED_POWER_W * r["set_level"] / 100 + 2
    return [
        r["set_level"],
        r["light"],
        r["voltage"],
        r["power"],
        r["temp"],
        r["light"] / max(r["set_level"], 1),     # колку светли во однос на наредбата
        r["power"] / expected_power,             # колку троши во однос на очекуваното
        r["temp"] - 0.35 * r["power"],           # „вишок“ температура
    ]


# ---------------- 2. ГЕНЕРИРАЊЕ ПОДАТОЦИ ----------------
def generate_dataset(samples_per_class=1500, seed=42):
    rng = np.random.RandomState(seed)
    X, y = [], []
    for fault_id in range(len(FAULTS)):
        for _ in range(samples_per_class):
            level = rng.choice([20, 70, 100])           # нивоата од нашиот систем
            X.append(to_features(simulate_reading(level, fault_id, rng)))
            y.append(fault_id)
    return np.array(X), np.array(y)


# ---------------- 3. ТРЕНИРАЊЕ ----------------
def train_and_save():
    X, y = generate_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=0, stratify=y)

    model = RandomForestClassifier(n_estimators=150, random_state=0)
    model.fit(X_train, y_train)

    print("=== Резултати на тест податоци ===")
    print(classification_report(y_test, model.predict(X_test), target_names=FAULTS_SHORT))
    print("Матрица на конфузија (редови = вистина, колони = предвидено):")
    print(confusion_matrix(y_test, model.predict(X_test)))

    joblib.dump(model, MODEL_FILE)
    print(f"\nМоделот е зачуван во {MODEL_FILE}")
    return model


# ---------------- 4. КОРИСТЕЊЕ ----------------
def load_model():
    try:
        return joblib.load(MODEL_FILE)
    except FileNotFoundError:
        print("Нема fault_model.pkl -> го тренирам сега...")
        return train_and_save()


def predict_fault(model, reading):
    """Враќа (ID на дефект, сигурност 0–1)."""
    proba = model.predict_proba([to_features(reading)])[0]
    fault_id = int(np.argmax(proba))
    return fault_id, float(proba[fault_id])


class TelemetrySimulator:
    """
    На макетата немаме сензори за напон/температура на секоја LED,
    па ги симулираме. За демо: со копче F „расипуваме“ случајна светилка,
    со R ги „поправаме“ сите.
    """
    def __init__(self, num_lamps=8):
        self.faults = [0] * num_lamps

    def inject_random_fault(self):
        lamp = random.randrange(len(self.faults))
        self.faults[lamp] = random.randint(1, len(FAULTS) - 1)
        print(f"[DEMO] Внесен дефект на светилка {lamp}: {FAULTS[self.faults[lamp]]}")

    def repair_all(self):
        self.faults = [0] * len(self.faults)
        print("[DEMO] Сите светилки се поправени")

    def read(self, lamp_id, set_level):
        return simulate_reading(set_level, self.faults[lamp_id])


if __name__ == "__main__":
    m = train_and_save()
    # Мал пример
    test = simulate_reading(100, 3)
    fid, conf = predict_fault(m, test)
    print(f"\nПример мерење: {test}\n-> {FAULTS[fid]} (сигурност {conf:.0%})")
