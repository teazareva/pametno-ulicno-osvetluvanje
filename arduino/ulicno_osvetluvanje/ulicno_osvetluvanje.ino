/*
  Мала улица – паметно улично осветлување
  Arduino Uno прима вредности за осветленост од симулацијата во прелистувачот
  преку USB (Web Serial) и ги пали LED-диодите на бредбордот.

  Формат на порака:  <v1,v2,v3,v4,v5>
  каде секоја вредност е 0–255 (0 = исклучено, 255 = максимално).

  Поврзување (5 светилки, за секоја):
    Пин -> отпорник 220 Ω -> долга нога на LED (+), кратка нога (–) -> GND
    Светилка 1 = D3, 2 = D5, 3 = D6, 4 = D9, 5 = D10
    (D11 е резерва за 6-та светилка, ако подоцна додадеш)
*/

const byte PINS[6] = {3, 5, 6, 9, 10, 11};   // PWM пинови на Uno
int vals[6];
int idx = 0;
long cur = 0;
bool inMsg = false;
unsigned long lastMsg = 0;

void setAll(int count) {
  for (byte i = 0; i < 6; i++) {
    int v = (i < count) ? constrain(vals[i], 0, 255) : 0;
    analogWrite(PINS[i], v);
  }
}

void setup() {
  Serial.begin(115200);
  for (byte i = 0; i < 6; i++) {
    pinMode(PINS[i], OUTPUT);
    analogWrite(PINS[i], 0);
  }
  // Краток тест при вклучување: секоја светилка засветува по ред
  for (byte i = 0; i < 6; i++) {
    analogWrite(PINS[i], 255);
    delay(150);
    analogWrite(PINS[i], 0);
  }
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (c == '<') {                       // почеток на порака
      inMsg = true; idx = 0; cur = 0;
    } else if (!inMsg) {
      continue;                           // игнорирај сè надвор од < >
    } else if (c >= '0' && c <= '9') {
      cur = cur * 10 + (c - '0');
    } else if (c == ',') {
      if (idx < 6) vals[idx++] = cur;
      cur = 0;
    } else if (c == '>') {                // крај на порака -> примени
      if (idx < 6) vals[idx++] = cur;
      setAll(idx);
      inMsg = false;
      lastMsg = millis();
    } else {
      inMsg = false;                      // неисправен знак -> отфрли
    }
  }

  // Ако симулацијата е затворена (нема пораки 5 s) -> изгаси сè
  if (lastMsg != 0 && millis() - lastMsg > 5000) {
    for (byte i = 0; i < 6; i++) vals[i] = 0;
    setAll(6);
    lastMsg = 0;
  }
}
