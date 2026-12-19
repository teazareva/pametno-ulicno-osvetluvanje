/*
  smart_street.ino — Arduino MEGA 2560 за макетата
  =================================================
  Прима од Python (USB Serial) линија од типот:
      L,100,100,100,20,20,70,70,20
  и ја поставува јачината на 8 LED диоди (светилки) со PWM.

  Поврзување:  пин 2..9  ->  отпорник 220 Ω  ->  LED (+)   ,  LED (-) -> GND
  (На Arduino MEGA пините 2–13 имаат PWM. Arduino UNO има само 6 PWM пина:
   3,5,6,9,10,11 – за 8 светилки користете MEGA или PCA9685 модул.)

  ВАЖНО: светилките се на 100 % / 70 % САМО кога камерата детектира возило / пешак.
  Без детекција -> 20 %.
  FAIL-SAFE: ако 5 секунди не стигне порака (паднал компјутерот/камерата),
  светилките се враќаат на FAILSAFE_LEVEL (20 %, исто како без детекција).
  Ако сакате при пад на системот улицата да е целосно осветлена, ставете 100.
*/

const int NUM_LAMPS = 8;
const int lampPins[NUM_LAMPS] = {2, 3, 4, 5, 6, 7, 8, 9};
const int BASE_LEVEL = 20;                 // % кога нема никој
const unsigned long FAILSAFE_MS = 5000;    // 5 s без порака -> FAILSAFE_LEVEL
const int FAILSAFE_LEVEL = 20;             // % при пад на врската (исто како без детекција)

unsigned long lastMessage = 0;
String line = "";

// Постави светилка i на ниво 0–100 %
void setLamp(int i, int level) {
  level = constrain(level, 0, 100);
  analogWrite(lampPins[i], map(level, 0, 100, 0, 255));  // PWM 0–255
}

// Ја чита линијата "L,a,b,c,..." и ги поставува светилките
void handleLine(String s) {
  if (!s.startsWith("L,")) return;
  int start = 2;
  for (int i = 0; i < NUM_LAMPS; i++) {
    int comma = s.indexOf(',', start);
    String part = (comma == -1) ? s.substring(start) : s.substring(start, comma);
    setLamp(i, part.toInt());
    if (comma == -1) break;
    start = comma + 1;
  }
  lastMessage = millis();
}

void setup() {
  Serial.begin(115200);
  for (int i = 0; i < NUM_LAMPS; i++) {
    pinMode(lampPins[i], OUTPUT);
    setLamp(i, BASE_LEVEL);     // старт: пригушено
  }
  lastMessage = millis();
}

void loop() {
  // Читаме знак по знак додека не дојде крај на линија
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '\n') { handleLine(line); line = ""; }
    else if (c != '\r') line += c;
  }

  // Fail-safe
  if (millis() - lastMessage > FAILSAFE_MS) {
    for (int i = 0; i < NUM_LAMPS; i++) setLamp(i, FAILSAFE_LEVEL);
  }
}
