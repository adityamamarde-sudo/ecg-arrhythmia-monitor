/*
 * ESP32 + AD8232 Single-Lead ECG Dual-Mode Streamer (USB Serial + BLE GATT)
 *
 * Hardware Signal Path:
 *   RA / LA / LL chest electrodes -> AD8232 -> ESP32 ADC1 (GPIO34)
 *   -> Streams simultaneously over:
 *      1) USB Serial @ 115200 baud:  ECG,<timestamp_ms>,<adc_12bit>,<lo_plus>,<lo_minus>
 *      2) BLE GATT Notify @ 250 Hz:  10-byte header + 25 x int16 samples
 *
 * Chest Electrode Placement (3-lead AD8232):
 *   - RA (Right Arm / White):  Right upper chest, below collarbone
 *   - LA (Left Arm / Black):   Left upper chest, below collarbone
 *   - LL (Left Leg / Red):     Lower left abdomen / left ribcage
 *
 * CRITICAL HUMAN SAFETY WARNING:
 *   This is an educational/research screening prototype, NOT a medical device.
 *   Never connect a person to mains-powered or unisolated hardware.
 *   - If streaming over USB to a laptop: UNPLUG the laptop AC charger (run on
 *     laptop battery only) or use a medical-grade USB isolator.
 *   - If streaming wirelessly over BLE: power the ESP32 from an isolated LiPo/USB
 *     battery pack.
 *   Contains NO pacemaker control or electrical stimulation output.
 */

#include <BLEDevice.h>
#include <BLEServer.h>
#include <BLEUtils.h>
#include <BLE2902.h>

// Pins (ESP32 DevKit v1 + AD8232)
static const int PIN_ECG_ADC = 34;     // AD8232 OUTPUT -> ESP32 ADC1_CH6 (0..3.3V)
static const int PIN_LO_PLUS = 32;     // AD8232 LO+
static const int PIN_LO_MINUS = 33;    // AD8232 LO-

// Sampling & BLE Batching
static const uint32_t SAMPLE_RATE_HZ = 250;
static const uint32_t SAMPLE_PERIOD_US = 1000000UL / SAMPLE_RATE_HZ;
static const uint8_t BATCH_SAMPLES = 25;  // 100 ms per BLE notification

// Documented GATT UUIDs (must match backend/ble_manager.py)
#define ECG_SERVICE_UUID      "4fafc201-1fb5-459e-8fcc-c5c9c331914b"
#define ECG_STREAM_CHAR_UUID  "beb5483e-36e1-4688-b7f5-ea07361b26a8"
#define ECG_STATUS_CHAR_UUID  "6e400003-b5a3-f393-e0a9-e50e24dcca9e"

// Packet flags (must match backend/ecg_stream.py)
static const uint8_t FLAG_LO_PLUS   = 0x01;
static const uint8_t FLAG_LO_MINUS  = 0x02;
static const uint8_t FLAG_ADC_12BIT = 0x04;

// Binary BLE packet layout: 10-byte header + N * int16 samples (little-endian)
struct __attribute__((packed)) EcgPacket {
  uint32_t seq_num;
  uint32_t timestamp_ms;
  uint8_t flags;
  uint8_t sample_count;
  int16_t samples[BATCH_SAMPLES];
};

BLEServer *pServer = nullptr;
BLECharacteristic *pStreamChar = nullptr;
BLECharacteristic *pStatusChar = nullptr;
bool deviceConnected = false;

uint32_t seqCounter = 0;
uint32_t lastSampleMicros = 0;
uint8_t batchIdx = 0;
EcgPacket txPacket;

class ServerCallbacks : public BLEServerCallbacks {
  void onConnect(BLEServer *server) override {
    deviceConnected = true;
    batchIdx = 0;
  }
  void onDisconnect(BLEServer *server) override {
    deviceConnected = false;
    BLEDevice::startAdvertising();
  }
};

void setup() {
  Serial.begin(115200);
  pinMode(PIN_LO_PLUS, INPUT_PULLDOWN);
  pinMode(PIN_LO_MINUS, INPUT_PULLDOWN);
  analogReadResolution(12);
  analogSetPinAttenuation(PIN_ECG_ADC, ADC_11db);  // Full 0..3.3V ADC range

  BLEDevice::init("ESP32_AD8232_ECG");
  BLEDevice::setMTU(247);

  pServer = BLEDevice::createServer();
  pServer->setCallbacks(new ServerCallbacks());

  BLEService *pService = pServer->createService(ECG_SERVICE_UUID);
  pStreamChar = pService->createCharacteristic(
    ECG_STREAM_CHAR_UUID,
    BLECharacteristic::PROPERTY_NOTIFY
  );
  pStreamChar->addDescriptor(new BLE2902());

  pStatusChar = pService->createCharacteristic(
    ECG_STATUS_CHAR_UUID,
    BLECharacteristic::PROPERTY_READ | BLECharacteristic::PROPERTY_NOTIFY
  );
  pStatusChar->addDescriptor(new BLE2902());
  pStatusChar->setValue("fs=250,adc=12bit,lead=AD8232_RA_LA_LL");

  pService->start();
  BLEAdvertising *pAdvertising = BLEDevice::getAdvertising();
  pAdvertising->addServiceUUID(ECG_SERVICE_UUID);
  pAdvertising->setScanResponse(true);
  BLEDevice::startAdvertising();

  lastSampleMicros = micros();
  Serial.println("# ESP32 AD8232 Dual-Mode ECG streamer ready (250 Hz, USB Serial + BLE)");
}

void loop() {
  uint32_t nowUs = micros();
  if ((uint32_t)(nowUs - lastSampleMicros) < SAMPLE_PERIOD_US) {
    return;
  }
  lastSampleMicros += SAMPLE_PERIOD_US;

  uint32_t nowMs = millis();
  bool loPlus = digitalRead(PIN_LO_PLUS) == HIGH;
  bool loMinus = digitalRead(PIN_LO_MINUS) == HIGH;
  // Always read the ADC sample so raw waveform remains inspectable while lead-off flags alert the app
  int16_t adcVal = (int16_t)analogRead(PIN_ECG_ADC);

  // 1) Stream over USB Serial (parsed by backend/serial_manager.py)
  Serial.print("ECG,");
  Serial.print(nowMs);
  Serial.print(",");
  Serial.print(adcVal);
  Serial.print(",");
  Serial.print(loPlus ? 1 : 0);
  Serial.print(",");
  Serial.println(loMinus ? 1 : 0);

  // 2) Batch & notify over BLE GATT when connected
  if (batchIdx == 0) {
    txPacket.timestamp_ms = nowMs;
    txPacket.flags = FLAG_ADC_12BIT | (loPlus ? FLAG_LO_PLUS : 0) | (loMinus ? FLAG_LO_MINUS : 0);
    txPacket.sample_count = BATCH_SAMPLES;
  } else {
    if (loPlus) txPacket.flags |= FLAG_LO_PLUS;
    if (loMinus) txPacket.flags |= FLAG_LO_MINUS;
  }

  txPacket.samples[batchIdx++] = adcVal;

  if (batchIdx >= BATCH_SAMPLES) {
    batchIdx = 0;
    if (deviceConnected) {
      txPacket.seq_num = seqCounter++;
      pStreamChar->setValue((uint8_t *)&txPacket, sizeof(EcgPacket));
      pStreamChar->notify();
    }
  }
}
