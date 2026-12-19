"""
light_logic.py — ПРАВИЛА ЗА ПАЛЕЊЕ НА СВЕТИЛКИТЕ
=================================================
Ова е „мозокот“ на системот. Го користат и main_camera.py (жива камера)
и energy_graphs.py (симулација на цела ноќ), па правилата се исти насекаде.

Правила (од нашата идеја):
  1) МОТОРНО ВОЗИЛО  -> моменталната + наредните 5 светилки на 100 %
                        (5 x 40 m = 200 m пред возилото)
  2) ПЕШАК            -> моменталната + наредната светилка на 70 %
  3) OVERRIDE         -> ако на иста светилка има и пешак и возило,
                        секогаш победува возилото (100 %)
  4) НЕМА ДЕТЕКЦИЈА   -> светилката е на BASE_LEVEL (20 %), НЕ на 100 %.
                        100 % е САМО кога камерата детектира возило,
                        70 % САМО кога детектира пешак.
  5) ЗАДРЖУВАЊЕ       -> светилката останува запалена уште HOLD_SECONDS
                        откако објектот ќе замине (нема трепкање)
"""

# ---------------- ПОДЕСУВАЊА ----------------
NUM_LAMPS = 8            # 150 cm макета / 20 cm растојание = 8 светилки
LAMP_SPACING_M = 40      # реално растојание меѓу столбови (на макета: 40 m / 200 = 20 cm)

VEHICLE_LEVEL = 100      # % за моторни возила
PED_LEVEL = 70           # % за пешаци
BASE_LEVEL = 20          # % кога нема никој (пригушено)

VEHICLE_LAMPS_AHEAD = 5  # колку светилки НАПРЕД се палат за возило (5 x 40 m = 200 m)
PED_LAMPS_AHEAD = 1      # колку светилки напред се палат за пешак

HOLD_SECONDS = 3.0       # колку секунди светилката останува запалена по поминувањето


class LightController:
    """Ги чува времињата кога последно била „побарана“ секоја светилка."""

    def __init__(self, num_lamps=NUM_LAMPS, hold_seconds=HOLD_SECONDS):
        self.n = num_lamps
        self.hold = hold_seconds
        # Време на последно барање од возило / пешак за секоја светилка
        self.last_vehicle = [-1e9] * num_lamps
        self.last_ped = [-1e9] * num_lamps

    def _lamps_to_light(self, lamp, direction, ahead):
        """
        Враќа листа светилки што треба да се запалат.
        direction = +1 (кон поголеми броеви), -1 (кон помали), 0 (непознато).
        Ако насоката е непозната (објектот штотуку се појавил или стои),
        палиме на ДВЕТЕ страни – побезбедно е.
        """
        directions = [direction] if direction != 0 else [1, -1]
        result = {lamp}
        for d in directions:
            for k in range(1, ahead + 1):
                i = lamp + k * d
                if 0 <= i < self.n:
                    result.add(i)
        return result

    def update(self, now, vehicles, pedestrians):
        """
        now         – моментално време во секунди
        vehicles    – листа од (број_на_светилка, насока) за секое возило
        pedestrians – листа од (број_на_светилка, насока) за секој пешак
        Враќа: листа со интензитети (%) за секоја светилка.
        """
        # 1) Запиши кои светилки се побарани сега
        for lamp, direction in vehicles:
            for i in self._lamps_to_light(lamp, direction, VEHICLE_LAMPS_AHEAD):
                self.last_vehicle[i] = now
        for lamp, direction in pedestrians:
            for i in self._lamps_to_light(lamp, direction, PED_LAMPS_AHEAD):
                self.last_ped[i] = now

        # 2) Одлучи интензитет за секоја светилка
        levels = []
        for i in range(self.n):
            if now - self.last_vehicle[i] <= self.hold:
                levels.append(VEHICLE_LEVEL)   # возило -> 100 % (OVERRIDE над пешак)
            elif now - self.last_ped[i] <= self.hold:
                levels.append(PED_LEVEL)       # само пешак -> 70 %
            else:
                levels.append(BASE_LEVEL)      # никој -> 20 %
        return levels


# Брз тест: python light_logic.py
if __name__ == "__main__":
    c = LightController()
    print("Возило на светилка 1, оди надесно :", c.update(0, [(1, +1)], []))
    c = LightController()
    print("Пешак на светилка 4, оди налево   :", c.update(0, [], [(4, -1)]))
    c = LightController()
    print("Пешак + возило (override)         :", c.update(0, [(3, +1)], [(4, +1)]))
    print("По 10 s без никој                 :", c.update(10, [], []))
