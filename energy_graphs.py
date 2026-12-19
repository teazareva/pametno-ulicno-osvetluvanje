"""
energy_graphs.py — ГРАФИЦИ ЗА ПОТРОШУВАЧКА: СТАР vs ПАМЕТЕН СИСТЕМ
===================================================================
Симулираме една цела ноќ (18:00 – 06:00) секунда по секунда на улица
со 8 светилки (исто како макетата, реално 280 m).

  * СТАР систем    -> сите светилки цела ноќ на 100 %
  * ПАМЕТЕН систем -> правилата од light_logic.py (20 % / 70 % / 100 %)

Прави два посебни графика:
  graf_motorni_vozila.png  – сценарио само со моторни возила
  graf_peshaci.png         – сценарио само со пешаци
и ги печати заштедите (kWh, денари, CO2).

Стартување:  python energy_graphs.py
"""
import matplotlib
matplotlib.use("Agg")  # црта во датотека, без прозорец
import matplotlib.pyplot as plt
import numpy as np

from light_logic import LightController, NUM_LAMPS, LAMP_SPACING_M

# ---------------- ПРЕТПОСТАВКИ (сменете ги по потреба) ----------------
LAMP_POWER_W = 100          # моќност на една LED светилка на 100 %
NIGHT_HOURS = list(range(18, 24)) + list(range(0, 6))   # 12 часа
PRICE_MKD_PER_KWH = 9.0     # ПРЕТПОСТАВКА: цена на струја за општина (ден/kWh) – проверете тарифа
CO2_KG_PER_KWH = 0.8        # ПРЕТПОСТАВКА: приближен фактор за мрежата (kg CO2/kWh)
MUNICIPALITY_LAMPS = 1000   # за проценка: колку светилки има една општина
STREET_LEN_M = (NUM_LAMPS - 1) * LAMP_SPACING_M          # 280 m

# Сообраќај по час (18h ... 05h) – типична градска улица
VEHICLES_PER_HOUR = [180, 150, 110, 80, 50, 30, 15, 10, 8, 12, 30, 70]
PEDESTRIANS_PER_HOUR = [80, 60, 45, 30, 18, 10, 5, 3, 2, 3, 8, 25]

# Бои за графиците
C_OLD, C_NEW, C_TRAFFIC = "#9AA0A6", "#F2A900", "#4C72B0"


def make_objects(per_hour, speed_range_ms, rng):
    """Случајно поминувања низ улицата (Поасон распределба по час)."""
    objects = []
    for h, rate in enumerate(per_hour):
        for _ in range(rng.poisson(rate)):
            start = h * 3600 + rng.uniform(0, 3600)
            speed = rng.uniform(*speed_range_ms)
            direction = rng.choice([1, -1])               # лево->десно или обратно
            objects.append((start, speed, direction))
    return objects


def simulate_night(vehicles, pedestrians):
    """Враќа интензитет (%) за секоја секунда и секоја светилка: [секунди x светилки]."""
    total_s = len(NIGHT_HOURS) * 3600
    ctrl = LightController()
    levels = np.zeros((total_s, NUM_LAMPS), dtype=np.uint8)

    def active_at(objs, t):
        out = []
        for start, speed, d in objs:
            dist = (t - start) * speed
            if 0 <= dist <= STREET_LEN_M:                       # објектот е на улицата
                x = dist if d == 1 else STREET_LEN_M - dist     # позиција во метри
                out.append((int(round(x / LAMP_SPACING_M)), d))  # најблиска светилка
        return out

    # подредени по време -> проверуваме само објекти што можат да се на улица
    vehicles.sort(); pedestrians.sort()
    for t in range(total_s):
        v = active_at([o for o in vehicles if o[0] <= t <= o[0] + STREET_LEN_M / o[1] + 1], t) if vehicles else []
        p = active_at([o for o in pedestrians if o[0] <= t <= o[0] + STREET_LEN_M / o[1] + 1], t) if pedestrians else []
        levels[t] = ctrl.update(t, v, p)
    return levels


def hourly_energy_kwh(levels):
    """kWh по час за паметниот систем."""
    watts = levels.astype(float) / 100 * LAMP_POWER_W      # W за секоја светилка секоја секунда
    per_hour_ws = watts.sum(axis=1).reshape(len(NIGHT_HOURS), 3600).sum(axis=1)
    return per_hour_ws / 3600 / 1000


def make_figure(title, traffic, traffic_label, levels, filename):
    hours_lbl = [f"{h:02d}" for h in NIGHT_HOURS]
    smart = hourly_energy_kwh(levels)
    old = np.full(len(NIGHT_HOURS), NUM_LAMPS * LAMP_POWER_W / 1000)   # 0.8 kWh секој час
    old_total, smart_total = old.sum(), smart.sum()
    saving = old_total - smart_total
    eff = saving / old_total * 100

    fig, ax = plt.subplots(2, 2, figsize=(14, 9))
    fig.suptitle(title, fontsize=16, fontweight="bold")

    # (1) Сообраќај
    a = ax[0, 0]
    a.bar(hours_lbl, traffic, color=C_TRAFFIC)
    a.set_title(f"{traffic_label} по час"); a.set_xlabel("Час"); a.set_ylabel("Број")

    # (2) Потрошувачка по час
    a = ax[0, 1]
    a.plot(hours_lbl, old, "-o", color=C_OLD, label="Стар систем (100 % цела ноќ)")
    a.plot(hours_lbl, smart, "-o", color=C_NEW, label="Паметен систем")
    a.fill_between(hours_lbl, smart, old, color=C_NEW, alpha=0.15, label="Заштеда")
    a.set_title("Потрошувачка по час (8 светилки)"); a.set_xlabel("Час"); a.set_ylabel("kWh")
    a.set_ylim(0, old.max() * 1.15); a.legend(loc="lower left")

    # (3) Вкупно за ноќ + ефикасност
    a = ax[1, 0]
    bars = a.bar(["Стар систем", "Паметен систем"], [old_total, smart_total], color=[C_OLD, C_NEW])
    for b, val in zip(bars, [old_total, smart_total]):
        a.text(b.get_x() + b.get_width() / 2, val, f"{val:.2f} kWh", ha="center", va="bottom", fontsize=11)
    a.set_title(f"Вкупно за една ноќ — ЗАШТЕДА {eff:.1f} %"); a.set_ylabel("kWh")
    year_street = saving * 365
    year_city = year_street / NUM_LAMPS * MUNICIPALITY_LAMPS
    a.text(0.5, 0.55,
           f"Разлика: {saving:.2f} kWh/ноќ\n"
           f"Улица (8 светилки), годишно: {year_street:.0f} kWh ≈ {year_street*PRICE_MKD_PER_KWH:,.0f} ден.\n"
           f"Општина ({MUNICIPALITY_LAMPS} светилки), годишно:\n"
           f"  {year_city/1000:.0f} MWh ≈ {year_city*PRICE_MKD_PER_KWH/1e6:.1f} мил. ден., "
           f"{year_city*CO2_KG_PER_KWH/1000:.0f} t CO₂",
           transform=a.transAxes, ha="center", fontsize=9.5,
           bbox=dict(boxstyle="round", fc="white", ec="#cccccc"))

    # (4) Пример: како „бранот“ светлина патува низ улицата (10 мин од 22:00)
    a = ax[1, 1]
    start = NIGHT_HOURS.index(22) * 3600
    im = a.imshow(levels[start:start + 600].T, aspect="auto", cmap="inferno",
                  vmin=0, vmax=100, origin="lower", extent=[0, 10, -0.5, NUM_LAMPS - 0.5])
    a.set_title("Интензитет на светилките 22:00–22:10"); a.set_xlabel("Минути"); a.set_ylabel("Светилка #")
    fig.colorbar(im, ax=a, label="%")

    fig.tight_layout()
    fig.savefig(filename, dpi=130)
    plt.close(fig)
    print(f"{title}: стар {old_total:.2f} kWh, паметен {smart_total:.2f} kWh, "
          f"заштеда {saving:.2f} kWh ({eff:.1f} %) -> {filename}")


if __name__ == "__main__":
    rng = np.random.default_rng(1)

    # Сценарио 1: само моторни возила (30–60 km/h)
    veh = make_objects(VEHICLES_PER_HOUR, (30 / 3.6, 60 / 3.6), rng)
    make_figure("Моторни возила — 100 % на моменталната + 5 наредни светилки",
                VEHICLES_PER_HOUR, "Моторни возила", simulate_night(veh, []),
                "graf_motorni_vozila.png")

    # Сценарио 2: само пешаци (1.1–1.6 m/s)
    ped = make_objects(PEDESTRIANS_PER_HOUR, (1.1, 1.6), rng)
    make_figure("Пешаци — 70 % на моменталната + наредната светилка",
                PEDESTRIANS_PER_HOUR, "Пешаци", simulate_night([], ped),
                "graf_peshaci.png")
