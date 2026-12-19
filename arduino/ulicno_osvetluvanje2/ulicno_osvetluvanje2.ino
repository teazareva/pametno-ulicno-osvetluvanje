const byte PINS[6] = {3, 5, 6, 9, 10, 11};   // PWM пинови на Uno
const byte RED_PIN = 12;                     // црвена LED – дефект
int vals[6];
bool faultNext = false;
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
  pinMode(RED_PIN, OUTPUT);
  digitalWrite(RED_PIN, LOW);
  // Краток тест при вклучување: секоја светилка засветува по ред
  for (byte i = 0; i < 6; i++) {
    analogWrite(PINS[i], 255);
    delay(150);
    analogWrite(PINS[i], 0);
  }
  digitalWrite(RED_PIN, HIGH); delay(300); digitalWrite(RED_PIN, LOW);
  Serial.println("READY");
}

void loop() {
  while (Serial.available()) {
    char c = Serial.read();
    if (faultNext) {                      // знак по F: 1 = дефект, 0 = исправно
      if (c == '1') digitalWrite(RED_PIN, HIGH);
      if (c == '0') digitalWrite(RED_PIN, LOW);
      faultNext = false;
      continue;
    }
    if (c == 'F') { faultNext = true; inMsg = false; continue; }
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
    digitalWrite(RED_PIN, LOW);
    lastMsg = 0;
  }
}
