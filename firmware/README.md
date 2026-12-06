# ESP32 + AD8232 Dual-Mode Acquisition Firmware (USB Serial + BLE)

## 1. Wiring & Chest Electrode Placement
- **AD8232 -> ESP32**:
  - `3.3V` -> ESP32 `3V3`
  - `GND` -> ESP32 `GND`
  - `OUTPUT` -> ESP32 `GPIO34` (`ADC1_CH6`, configured with `ADC_11db` for 0–3.3 V range)
  - `LO+` -> ESP32 `GPIO32`
  - `LO-` -> ESP32 `GPIO33`
- **3-Electrode Chest Placement (Single-Lead)**:
  - **RA** (Right Arm): right upper chest, just below the collarbone
  - **LA** (Left Arm): left upper chest, just below the collarbone
  - **LL** (Left Leg): lower left ribcage / abdomen
  - *(Wait ~5 seconds after attaching pads and keep still so AD8232 baseline settles and `LO+`/`LO-` clear.)*

## 2. Electrical Isolation Safety Rules
- **Never connect a person to mains-powered or unisolated equipment.**
- **If connecting ESP32 to your laptop via USB cable:** Unplug the laptop AC power adapter so the laptop runs strictly on its internal battery (or place a medical-grade USB isolator inline).
- **If using BLE wirelessly:** Power the ESP32 from an isolated USB power bank or LiPo battery.
- **Scope:** Educational/research single-lead ECG screening prototype only. Contains no pacemaker control or electrical stimulation.

## 3. Streaming Modes Supported Simultaneously
### Mode A: USB Serial (Plug & Play via COM Port)
- **Baud rate:** `115200`
- **Line format:** `ECG,<timestamp_ms>,<adc_12bit>,<lo_plus>,<lo_minus>` at `250 Hz`
- Also compatible in `backend/serial_manager.py` with plain `Serial.println(analogRead(34));` single-column integer streams.

### Mode B: BLE GATT Wireless
- **Device Name:** `ESP32_AD8232_ECG`
- **Service UUID:** `4fafc201-1fb5-459e-8fcc-c5c9c331914b`
- **ECG Stream Characteristic (Notify):** `beb5483e-36e1-4688-b7f5-ea07361b26a8`
- **Status Characteristic (Read/Notify):** `6e400003-b5a3-f393-e0a9-e50e24dcca9e`
- **Sampling Frequency:** `250 Hz` (`BATCH_SAMPLES = 25`, 10 packets/sec)
- **Packet Layout (60 bytes, little-endian):** `uint32 seq_num`, `uint32 timestamp_ms`, `uint8 flags`, `uint8 sample_count`, `int16[25] samples`

## 4. Saving Real Chest Captures for Hardware Validation
In the **Real-Time Monitoring** tab, click **Save AD8232 Validation File** after streaming your chest ECG, then run:
```powershell
.\.venv\Scripts\python.exe -m ml.hardware_validation
```
or click **Run Hardware Validation** on the **Model Performance** tab.
