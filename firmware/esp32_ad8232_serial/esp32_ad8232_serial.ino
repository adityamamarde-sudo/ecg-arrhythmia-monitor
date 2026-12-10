/*
 * ESP32 + AD8232 Single-Lead ECG Streamer (Lightweight USB Serial Only)
 *
 * Compiles much faster than the BLE+Serial sketch because it does not build
 * the Bluetooth stack. Streams 250 Hz samples on USB Serial at 115200 baud:
 *   ECG,<timestamp_ms>,<adc_12bit>,<lo_plus>,<lo_minus>
 *
 * Wiring:
 *   AD8232 3.3V   -> ESP32 3V3
 *   AD8232 GND    -> ESP32 GND
 *   AD8232 OUTPUT -> ESP32 GPIO 34
 *   AD8232 LO+    -> ESP32 GPIO 32
 *   AD8232 LO-    -> ESP32 GPIO 33
 *
 * SAFETY: Unplug laptop AC charger (run on battery) or use a USB isolator
 * when wearing chest electrodes.
 */

static const int PIN_ECG_ADC  = 34;
static const int PIN_LO_PLUS  = 32;
static const int PIN_LO_MINUS = 33;

static const uint32_t SAMPLE_RATE_HZ = 250;
static const uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;

uint32_t lastSampleMicros = 0;

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LO_PLUS, INPUT_PULLDOWN);
  pinMode(PIN_LO_MINUS, INPUT_PULLDOWN);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG_ADC, ADC_11db);

  lastSampleMicros = micros();
  Serial.println("# ESP32 AD8232 USB Serial ECG streamer ready (250 Hz)");
}

void loop() {
  uint32_t nowUs = micros();
  if ((uint32_t)(nowUs - lastSampleMicros) < SAMPLE_PERIOD_US) {
    return;
  }
  lastSampleMicros += SAMPLE_PERIOD_US;

  bool loPlus = digitalRead(PIN_LO_PLUS) == HIGH;
  bool loMinus = digitalRead(PIN_LO_MINUS) == HIGH;
  // Always read the ADC sample so raw waveform remains visible while lead-off flags alert the app
  int16_t adcVal = (int16_t)analogRead(PIN_ECG_ADC);

  Serial.print("ECG,");
  Serial.print(millis());
  Serial.print(",");
  Serial.print(adcVal);
  Serial.print(",");
  Serial.print(loPlus ? 1 : 0);
  Serial.print(",");
  Serial.println(loMinus ? 1 : 0);
}
