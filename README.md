# Single-Lead ECG Arrhythmia Screening Prototype (ESP32 + AD8232)

> **Important Safety Notice:** This project is an **educational and research screening prototype**, NOT a clinically validated medical diagnostic or treatment device. Single-lead ECG cannot diagnose myocardial infarction or replace 12-lead clinical ECG evaluation. The **Pacemaker Connection** panel is strictly simulation-only and contains no pacemaker protocol or electrical stimulation control.

## Project Architecture
- `ml/` — Modular offline WFDB data pipeline (`datasets.py`, `wfdb_loader.py`, `dataset_audit.py`, `preprocessing.py`, `features.py`, `splits.py`, `train_stage1.py`, `evaluate.py`, `stage2_registry.py`, `hardware_validation.py`, `download_datasets.py`)
- `backend/` — FastAPI server, BLE GATT client (`ble_manager.py`), packet decoder/loss detector (`ecg_stream.py`), shared DSP & beat detection (`signal_processing.py`, `beat_detection.py`), uncertainty-gated inference (`model_inference.py`), dataset analysis (`dataset_manager.py`), patient & session storage (`patient_manager.py`, `recording_manager.py`), conservative screening alerts (`alert_manager.py`), and simulation-only pacemaker panel (`pacemaker_simulator.py`)
- `frontend/` — Dark-theme medical-research dashboard with 7 views (Overview, Dataset Mode, Real-Time Monitoring, Patient Records, Model Performance, Pacemaker Simulation, Settings / Device Connection)
- `firmware/` — ESP32 + AD8232 BLE GATT streaming sketch (`esp32_ad8232_ble.ino`) & wiring/isolation instructions
- `tests/` — Pytest suite covering DSP parity, SQI gating, BLE packet loss, patient-wise leakage guards, WFDB provenance, pacemaker safety, and API routes

## Supported PhysioNet Datasets
1. **MIT-BIH Arrhythmia Database** (`mitdb`) — `https://physionet.org/content/mitdb/1.0.0/`
2. **MIT-BIH Atrial Fibrillation Database** (`afdb`) — `https://physionet.org/content/afdb/1.0.0/`
3. **PhysioNet/CinC Challenge 2017** (`challenge2017`) — `https://physionet.org/content/challenge-2017/1.0.0/`
4. **MIT-BIH Malignant Ventricular Arrhythmia Database** (`vfdb`) — `https://physionet.org/content/vfdb/1.0.0/`
5. **MIT-BIH Supraventricular Arrhythmia Database** (`svdb`) — `https://physionet.org/content/svdb/1.0.0/`
6. **MIT-BIH Normal Sinus Rhythm Database** (`nsrdb`) — `https://physionet.org/content/nsrdb/1.0.0/`

## Quick Start
```powershell
# 1. Activate environment
.\.venv\Scripts\Activate.ps1

# 2. Download sample or full PhysioNet WFDB datasets
python -m ml.download_datasets --mode sample   # or --mode full

# 3. Audit verified channels & annotations (no invented labels)
python -m ml.dataset_audit

# 4. Train Stage 1 classifier with patient-wise splits & imbalance handling
python -m ml.train_stage1

# 5. (Optional) Train modular Stage 2 rhythm heads
python -c "from ml.stage2_registry import train_stage2_head; print(train_stage2_head('ventricular_tachycardia'))"

# 6. Validate on actual AD8232 hardware captures in data/ad8232_recordings/
python -m ml.hardware_validation

# 7. Launch dashboard & FastAPI server
uvicorn backend.app:app --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` in your browser.
