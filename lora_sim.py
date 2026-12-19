"""
lora_sim.py — СИМУЛАЦИЈА НА LoRaWAN КОМУНИКАЦИЈА
=================================================
На макетата немаме вистински LoRaWAN гејтвеј, па ги СИМУЛИРАМЕ пораките:
  * ги правиме вистинските бајти (payload) што би се пратиле
  * пресметуваме колку време пакетот е „во воздух“ (airtime) -> латенција

Два типа пораки:
  ↓ DOWNLINK (команда до светилка): 2 бајти  = [ID на светилка, интензитет %]
  ↑ UPLINK  (телеметрија од светилка): 9 бајти = ID, интензитет, напон,
                                       потрошувачка, температура, светлина, дефект

Во вистинска општинска мрежа овие исти бајти се праќаат преку
сопствен гејтвеј (пр. ChirpStack сервер) или The Things Network.
"""
import math
import struct


class LoRaSimulator:
    def __init__(self, spreading_factor=7, bandwidth_hz=125_000, verbose=True):
        # SF7 / 125 kHz = најбрз LoRa режим (погоден за урбана средина 2–5 km)
        self.sf = spreading_factor
        self.bw = bandwidth_hz
        self.verbose = verbose
        self.packets_sent = 0
        self.bytes_sent = 0
        self.last_message = ""

    def airtime_ms(self, app_payload_bytes):
        """Стандардна LoRa формула за време на пренос (Semtech AN1200.13)."""
        pl = app_payload_bytes + 13            # +13 бајти LoRaWAN заглавје
        t_sym = (2 ** self.sf) / self.bw * 1000  # време на еден симбол (ms)
        de = 1 if self.sf >= 11 else 0           # low data rate optimize
        n_payload = 8 + max(math.ceil((8 * pl - 4 * self.sf + 28 + 16) /
                                      (4 * (self.sf - 2 * de))) * 5, 0)
        return (8 + 4.25) * t_sym + n_payload * t_sym

    # ---------- DOWNLINK: команда за интензитет ----------
    def send_commands(self, old_levels, new_levels):
        """Праќа порака САМО за светилките што го смениле интензитетот."""
        for lamp_id, level in enumerate(new_levels):
            if old_levels is not None and old_levels[lamp_id] == level:
                continue  # нема промена -> не трошиме ефир
            payload = bytes([lamp_id, level])      # 2 бајти!
            self._log(f"[LoRa DOWN] Svetilka {lamp_id} -> {level}%  "
                      f"payload=0x{payload.hex()} ({len(payload)} B, "
                      f"~{self.airtime_ms(len(payload)):.0f} ms)", payload)

    # ---------- UPLINK: телеметрија + дефект ----------
    @staticmethod
    def encode_telemetry(lamp_id, reading, fault_id):
        """Ги пакува мерењата во 9 бајти (струкура: >BBHHbBB)."""
        return struct.pack(
            ">BBHHbBB",
            lamp_id,
            int(reading["set_level"]),
            int(reading["voltage"] * 10),               # 0.1 V точност
            int(min(reading["power"], 6500) * 10),      # 0.1 W точност
            int(max(-128, min(127, reading["temp"]))),  # °C
            int(max(0, min(255, reading["light"]))),    # % светлина
            fault_id,
        )

    @staticmethod
    def decode_telemetry(payload):
        lamp_id, lvl, v, p, t, light, fault = struct.unpack(">BBHHbBB", payload)
        return dict(lamp_id=lamp_id, set_level=lvl, voltage=v / 10, power=p / 10,
                    temp=t, light=light, fault_id=fault)

    def send_telemetry(self, lamp_id, reading, fault_id):
        payload = self.encode_telemetry(lamp_id, reading, fault_id)
        self._log(f"[LoRa UP]   Svetilka {lamp_id} telemetrija payload=0x{payload.hex()} "
                  f"({len(payload)} B, ~{self.airtime_ms(len(payload)):.0f} ms)", payload)

    def _log(self, text, payload):
        self.packets_sent += 1
        self.bytes_sent += len(payload)
        self.last_message = text
        if self.verbose:
            print(text)


if __name__ == "__main__":
    lora = LoRaSimulator()
    lora.send_commands([20] * 8, [100, 100, 100, 20, 20, 20, 20, 20])
    r = dict(set_level=100, voltage=229.6, power=101.8, temp=41.2, light=98)
    p = lora.encode_telemetry(3, r, 0)
    lora.send_telemetry(3, r, 0)
    print("Декодирано:", lora.decode_telemetry(p))
