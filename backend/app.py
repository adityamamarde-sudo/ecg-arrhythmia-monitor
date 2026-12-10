"""FastAPI application for the ECG Intelligent Cardiac Monitoring & Arrhythmia Screening prototype."""

import asyncio
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from backend.alert_manager import AlertManager
from backend.beat_detection import BeatDetector
from backend.ble_manager import BLEManager
from backend.dataset_manager import DatasetManager
from backend.ecg_stream import ECGStreamBuffer
from backend.emergency_manager import EmergencyManager
from backend.model_inference import ModelInferenceEngine
from backend.pacemaker_simulator import PacemakerSimulator
from backend.patient_manager import PatientManager
from backend.recording_manager import RecordingManager
from backend.report_manager import ReportManager
from backend.serial_manager import SerialManager
from backend.signal_processing import SignalProcessor
from ml.config import (
    AD8232_DATA_DIR,
    AUDIT_PATH,
    HARDWARE_VALIDATION_PATH,
    PROJECT_ROOT,
    SPLIT_MANIFEST_PATH,
    STAGE1_CLASSES,
    STAGE1_DISPLAY_NAMES,
    UNCERTAIN_LABEL,
)
from ml.dataset_audit import run_dataset_audit
from ml.hardware_validation import validate_ad8232_recordings
from ml.preprocessing import ad8232_adc_to_mv
from ml.stage2_registry import get_stage2_registry_status
from ml.validation_examples import VALIDATION_PROOF_PATH, generate_validation_proof

FRONTEND_DIR = PROJECT_ROOT / "frontend"


class AnalyzeRecordRequest(BaseModel):
    dataset_id: str
    record_name: str
    duration_sec: float = Field(default=30.0, ge=5.0, le=120.0)
    start_sec: float = Field(default=0.0, ge=0.0)
    invert_polarity: bool = False


class AnalyzeAD8232Request(BaseModel):
    filename: str
    duration_sec: float = Field(default=30.0, ge=5.0, le=120.0)
    invert_polarity: bool = False


class BLEConnectRequest(BaseModel):
    address: str
    device_name: Optional[str] = None
    sampling_rate_hz: float = Field(default=250.0, ge=50.0, le=1000.0)


class BLEReplayRequest(BaseModel):
    source_type: str = Field(pattern="^(physionet|ad8232)$")
    dataset_id: Optional[str] = None
    record_name: Optional[str] = None
    ad8232_file: Optional[str] = None


class SerialConnectRequest(BaseModel):
    port: str
    baudrate: int = Field(default=115200, ge=9600, le=921600)
    sampling_rate_hz: float = Field(default=250.0, ge=50.0, le=1000.0)


class SaveAD8232CaptureRequest(BaseModel):
    filename: Optional[str] = None
    ground_truth_label: Optional[str] = None


class BrowserBatchRequest(BaseModel):
    type: str = Field(default="browser_adc_batch", pattern="^(browser_adc_batch|browser_ble_packet)$")
    samples_adc: Optional[List[float]] = None
    lead_off: bool = False
    bytes: Optional[List[int]] = None


class BrowserStreamSessionRequest(BaseModel):
    action: str = Field(pattern="^(start|stop)$")
    mode: str = Field(default="browser_web_serial", pattern="^(browser_web_serial|browser_web_ble)$")
    sampling_rate_hz: float = Field(default=250.0, ge=50.0, le=1000.0)


class PatientCreateRequest(BaseModel):
    patient_id: str
    display_alias: str = ""
    age_group: str = "unspecified"
    sex: str = "unspecified"
    consent_status: str = "research_consent_confirmed"
    notes: str = ""
    emergency_contact_name: str = ""
    emergency_contact_phone: str = ""
    emergency_contact_relation: str = ""
    clinician_name: str = ""


class EmergencyConfigRequest(BaseModel):
    enabled: Optional[bool] = None
    auto_trigger_on_critical: Optional[bool] = None
    countdown_seconds: Optional[int] = Field(default=None, ge=0, le=120)
    cooldown_seconds: Optional[int] = Field(default=None, ge=5, le=600)
    emergency_services_number: Optional[str] = None
    primary_contact_name: Optional[str] = None
    primary_contact_phone: Optional[str] = None
    secondary_contact_phone: Optional[str] = None
    webhook_url: Optional[str] = None
    twilio_account_sid: Optional[str] = None
    twilio_auth_token: Optional[str] = None
    twilio_from_number: Optional[str] = None
    twilio_enable_voice_call: Optional[bool] = None
    twilio_enable_sms: Optional[bool] = None
    enable_audio_siren: Optional[bool] = None
    enable_browser_notification: Optional[bool] = None


class EmergencyTriggerRequest(BaseModel):
    patient_id: str = "UNASSIGNED"
    trigger_type: str = "manual_heart_attack_sos"
    reason: str = "Manual Heart Attack / Cardiac Emergency SOS activated"
    hr_bpm: Optional[float] = None
    predicted_class: Optional[str] = None
    urgency_level: str = "emergency_warning"
    symptoms: List[str] = Field(default_factory=list)
    is_test: bool = False


class RecordingStartRequest(BaseModel):
    patient_id: str
    invert_polarity: bool = False


class RecordingStopRequest(BaseModel):
    save: bool = True
    patient_id: Optional[str] = None


class PacemakerToggleRequest(BaseModel):
    enabled: bool


class PacemakerTriggerRequest(BaseModel):
    label: str = "Synthetic demo pacing marker"


class SettingsUpdateRequest(BaseModel):
    notch_freq_hz: Optional[float] = None
    apply_notch: Optional[bool] = None
    invert_polarity: Optional[bool] = None


class RuntimeCoordinator:
    """Coordinates live streaming, recording state, inference, and WebSocket broadcasts."""

    def __init__(self) -> None:
        self.inference_engine = ModelInferenceEngine()
        self.signal_processor = SignalProcessor(self.inference_engine.preprocessing_config)
        self.beat_detector = BeatDetector()
        self.stream_buffer = ECGStreamBuffer(orig_fs=250.0, config=self.signal_processor.config)
        self.ble_manager = BLEManager(self.stream_buffer, on_packet_callback=self.on_stream_packet)
        self.serial_manager = SerialManager(self.stream_buffer, on_packet_callback=self.on_stream_packet)
        self.dataset_manager = DatasetManager(
            self.signal_processor,
            self.beat_detector,
            self.inference_engine,
        )
        self.patient_manager = PatientManager()
        self.recording_manager = RecordingManager()
        self.alert_manager = AlertManager()
        self.emergency_manager = EmergencyManager()
        self.report_manager = ReportManager(
            signal_processor=self.signal_processor,
            beat_detector=self.beat_detector,
            inference_engine=self.inference_engine,
            patient_manager=self.patient_manager,
            recording_manager=self.recording_manager,
            emergency_manager=self.emergency_manager,
        )
        self.pacemaker_sim = PacemakerSimulator()

        self.invert_polarity: bool = False
        self.recording_state: str = "idle"  # idle | recording | paused
        self.recording_patient_id: Optional[str] = None
        self.recording_start_utc: Optional[str] = None
        self.recording_start_monotonic: Optional[float] = None
        self.recorded_samples_mv: List[float] = []
        self.recorded_sqi_history: List[Dict[str, Any]] = []
        self.recorded_events: List[Dict[str, Any]] = []
        self.latest_prediction: Optional[Dict[str, Any]] = None
        self.latest_hr_bpm: float = 0.0
        self.ws_clients: set[WebSocket] = set()
        self._last_pushed_total_samples: int = 0

    def _elapsed_sec(self) -> float:
        if self.recording_start_monotonic is None:
            return 0.0
        return max(0.0, time.monotonic() - self.recording_start_monotonic)

    async def on_stream_packet(self) -> None:
        """Handle newly buffered samples: append to active recording, run window inference, broadcast."""
        total = self.stream_buffer.total_samples
        new_count = max(0, total - self._last_pushed_total_samples)
        self._last_pushed_total_samples = total

        tail_raw: List[float] = []
        if new_count > 0 and self.stream_buffer.samples_mv:
            take = min(new_count, len(self.stream_buffer.samples_mv))
            tail_raw = list(self.stream_buffer.samples_mv)[-take:]
            if self.invert_polarity:
                tail_raw = [-v for v in tail_raw]
            if self.recording_state == "recording":
                self.recorded_samples_mv.extend(tail_raw)

        win_payload = self.stream_buffer.pop_ready_window()
        new_alert: Optional[Dict[str, Any]] = None
        emergency_trigger: Optional[Dict[str, Any]] = None

        if win_payload is not None:
            def _infer_window():
                filtered, norm, sqi = self.signal_processor.process_window(
                    raw_samples=win_payload["samples_mv"],
                    orig_fs=self.stream_buffer.orig_fs,
                    lead_off=bool(win_payload["lead_off"]),
                    raw_adc_values=win_payload["raw_adc"],
                    invert_polarity=self.invert_polarity,
                )
                pred = self.inference_engine.predict_window(
                    normalized_window=norm,
                    sqi=sqi,
                    filtered_window=filtered,
                    units="mV (AD8232 est.)" if self.ble_manager.source_mode != "recorded_replay" else "mV",
                    window_label=f"5.0 s live window",
                    lead_off=bool(win_payload["lead_off"]),
                    is_corrupted_window=bool(win_payload["is_corrupted_window"]),
                    missing_ratio=float(win_payload["missing_ratio"]),
                )
                beats = self.beat_detector.detect(filtered, fs=float(self.signal_processor.config.target_fs))
                return sqi, pred, beats

            sqi, pred, beats = await asyncio.to_thread(_infer_window)
            if beats["hr_bpm"] > 0:
                self.latest_hr_bpm = float(beats["hr_bpm"])
            elif pred.get("hr_bpm", 0.0) > 0:
                self.latest_hr_bpm = float(pred["hr_bpm"])

            pred["hr_bpm"] = self.latest_hr_bpm
            pred["r_peaks_in_window"] = beats["r_peaks"]
            self.latest_prediction = pred

            elapsed = self._elapsed_sec()
            if self.recording_state == "recording":
                self.recorded_sqi_history.append({
                    "elapsed_sec": round(elapsed, 2),
                    "score": sqi.score,
                    "is_acceptable": sqi.is_acceptable,
                })

            new_alert = self.alert_manager.evaluate_prediction(
                pred,
                elapsed_sec=elapsed,
                source=(
                    "usb_serial"
                    if self.serial_manager.connection_state != "disconnected"
                    else self.ble_manager.source_mode
                ),
            )
            if new_alert is not None and self.recording_state == "recording":
                self.recorded_events.append(new_alert)

            emergency_trigger = self.emergency_manager.evaluate_prediction_for_emergency(
                pred,
                patient_id=self.recording_patient_id,
            )
            if emergency_trigger is not None and emergency_trigger.get("countdown_seconds", 10) == 0:
                pid_emg = self.recording_patient_id or "UNASSIGNED"
                p_prof = self.patient_manager.get_patient(pid_emg)
                dispatched = await self.emergency_manager.trigger_emergency(
                    patient_id=pid_emg,
                    trigger_type="auto_critical_rhythm",
                    reason=emergency_trigger["reason"],
                    hr_bpm=emergency_trigger.get("hr_bpm"),
                    predicted_class=emergency_trigger.get("predicted_class"),
                    urgency_level=emergency_trigger.get("urgency_level", "emergency_warning"),
                    patient_profile=p_prof,
                )
                emergency_trigger["dispatched_event"] = dispatched

        if self.ws_clients:
            # Broadcast compact live telemetry frame + cleanly filtered rolling window
            tail_filtered = []
            waveform_window: List[float] = []
            buf_len = len(self.stream_buffer.samples_mv)
            if buf_len >= 2:
                recent = list(self.stream_buffer.samples_mv)[-min(1250, buf_len):]
                if len(recent) >= 32:
                    proc = self.signal_processor.process_full_recording(
                        recent,
                        orig_fs=self.stream_buffer.orig_fs,
                        invert_polarity=self.invert_polarity,
                    )
                else:
                    arr = np.asarray(recent, dtype=np.float64)
                    if self.invert_polarity:
                        arr = -arr
                    proc = arr - np.median(arr)
                waveform_window = [round(float(v), 5) for v in proc.tolist()]
                take_f = min(len(tail_raw) if tail_raw else 25, proc.size)
                tail_filtered = waveform_window[-take_f:]

            msg = {
                "type": "telemetry",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "connection_state": (
                    self.serial_manager.connection_state
                    if self.serial_manager.connection_state != "disconnected"
                    else self.ble_manager.connection_state
                ),
                "source_mode": (
                    "usb_serial"
                    if self.serial_manager.connection_state != "disconnected"
                    else self.ble_manager.source_mode
                ),
                "recording_state": self.recording_state,
                "elapsed_sec": round(self._elapsed_sec(), 1),
                "hr_bpm": self.latest_hr_bpm,
                "samples_filtered": tail_filtered,
                "waveform_window": waveform_window,
                "stream": self.stream_buffer.get_status(),
                "prediction": self.latest_prediction if win_payload is not None else None,
                "alert": new_alert,
                "emergency_trigger": emergency_trigger,
            }
            dead: List[WebSocket] = []
            for ws in list(self.ws_clients):
                try:
                    await ws.send_json(msg)
                except Exception:
                    dead.append(ws)
            for ws in dead:
                self.ws_clients.discard(ws)

    def start_recording(self, patient_id: str, invert_polarity: bool = False) -> Dict[str, Any]:
        if not patient_id.strip():
            raise ValueError("Select or register a patient before starting recording.")
        self.invert_polarity = bool(invert_polarity)
        self.recording_state = "recording"
        self.recording_patient_id = patient_id.strip()
        self.recording_start_utc = datetime.now(timezone.utc).isoformat()
        self.recording_start_monotonic = time.monotonic()
        self.recorded_samples_mv = []
        self.recorded_sqi_history = []
        self.recorded_events = []
        return self.get_realtime_state()

    def toggle_pause(self) -> Dict[str, Any]:
        if self.recording_state == "recording":
            self.recording_state = "paused"
        elif self.recording_state == "paused":
            self.recording_state = "recording"
        return self.get_realtime_state()

    def stop_recording(self, save: bool = True, fallback_patient_id: Optional[str] = None) -> Dict[str, Any]:
        saved_session = None
        pid = self.recording_patient_id or (fallback_patient_id.strip() if fallback_patient_id else None)
        samples_to_save = list(self.recorded_samples_mv)
        if not samples_to_save and self.recording_state == "idle" and len(self.stream_buffer.samples_mv) >= 250:
            samples_to_save = list(self.stream_buffer.samples_mv)
            if self.invert_polarity:
                samples_to_save = [-v for v in samples_to_save]

        if save and pid and samples_to_save:
            end_utc = datetime.now(timezone.utc).isoformat()
            preds = [e.get("predicted_class") for e in self.recorded_events if e.get("predicted_class")]
            dom = (
                self.latest_prediction.get("predicted_class")
                if self.latest_prediction
                else (preds[0] if preds else UNCERTAIN_LABEL)
            )
            conf = float(self.latest_prediction.get("confidence", 0.0)) if self.latest_prediction else 0.0
            stream_stat = self.stream_buffer.get_status()
            saved_session = self.recording_manager.save_session(
                patient_id=pid,
                device_id=self.ble_manager.device_id or "ESP32_AD8232",
                start_timestamp=self.recording_start_utc or end_utc,
                end_timestamp=end_utc,
                sampling_frequency=self.stream_buffer.orig_fs,
                lead_configuration=self.ble_manager.lead_config,
                samples_mv=samples_to_save,
                sqi_indicators=self.recorded_sqi_history,
                model_version=self.inference_engine.model_version,
                events=self.recorded_events,
                warnings=stream_stat.get("warnings", []),
                missing_data_indicators={
                    "packets_received": stream_stat.get("packets_received", 0),
                    "packets_lost": stream_stat.get("packets_lost", 0),
                    "packet_loss_percent": stream_stat.get("packet_loss_percent", 0.0),
                },
                dominant_class=str(dom),
                mean_confidence=conf,
                source_mode=self.ble_manager.source_mode,
                latest_measurements=self.latest_prediction.get("measurements") if self.latest_prediction else None,
                latest_explanation=self.latest_prediction.get("explanation") if self.latest_prediction else None,
                latest_guidance=self.latest_prediction.get("guidance") if self.latest_prediction else None,
            )

        self.recording_state = "idle"
        self.recording_start_monotonic = None
        return {"state": self.get_realtime_state(), "saved_session": saved_session}

    def get_realtime_state(self) -> Dict[str, Any]:
        recent_mv = list(self.stream_buffer.samples_mv)[-int(self.stream_buffer.orig_fs * 10):]
        filtered_recent: List[float] = []
        if len(recent_mv) >= 32:
            proc = self.signal_processor.process_full_recording(
                recent_mv,
                orig_fs=self.stream_buffer.orig_fs,
                invert_polarity=self.invert_polarity,
            )
            filtered_recent = [round(float(v), 5) for v in proc.tolist()]
        elif len(recent_mv) >= 2:
            arr = np.asarray(recent_mv, dtype=np.float64)
            if self.invert_polarity:
                arr = -arr
            filtered_recent = [round(float(v), 5) for v in (arr - np.median(arr)).tolist()]

        return {
            "recording_state": self.recording_state,
            "patient_id": self.recording_patient_id,
            "start_timestamp": self.recording_start_utc,
            "elapsed_sec": round(self._elapsed_sec(), 1) if self.recording_state != "idle" else 0.0,
            "recorded_sample_count": len(self.recorded_samples_mv),
            "hr_bpm": self.latest_hr_bpm,
            "latest_prediction": self.latest_prediction,
            "ble": self.ble_manager.get_status(),
            "serial": self.serial_manager.get_status(),
            "recent_waveform_filtered": filtered_recent,
            "alerts": self.alert_manager.list_alerts(limit=25),
        }


coordinator = RuntimeCoordinator()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    # Warm up deferred models in background after port binding so cloud health checks pass fast
    loader_task = asyncio.create_task(asyncio.to_thread(coordinator.inference_engine.ensure_loaded))
    try:
        yield
    finally:
        loader_task.cancel()
        coordinator.serial_manager.disconnect()
        await coordinator.ble_manager.disconnect()


app = FastAPI(
    title="ECG Intelligent Monitoring & Arrhythmia Screening Prototype",
    version="1.0.0",
    lifespan=lifespan,
)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok",
        "model_loaded": coordinator.inference_engine.is_loaded,
        "model_version": coordinator.inference_engine.model_version,
        "stage1_classes": [
            {"id": c, "display_name": STAGE1_DISPLAY_NAMES.get(c, c)}
            for c in STAGE1_CLASSES
        ],
        "uncertain_label": UNCERTAIN_LABEL,
        "disclaimer": "Educational/research ECG screening prototype — NOT a clinically validated diagnostic or treatment device.",
    }


@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    return {
        "realtime": coordinator.get_realtime_state(),
        "recent_recordings": coordinator.recording_manager.list_sessions()[:8],
        "recent_alerts": coordinator.alert_manager.list_alerts(limit=10),
        "model_loaded": coordinator.inference_engine.is_loaded,
        "model_version": coordinator.inference_engine.model_version,
        "pacemaker_sim": coordinator.pacemaker_sim.get_state(),
        "disclaimer": "Research screening prototype — not for diagnosis or treatment.",
    }


@app.get("/api/datasets/catalog")
def get_datasets_catalog() -> Dict[str, Any]:
    return coordinator.dataset_manager.list_local_catalog()


@app.get("/api/datasets/audit")
def get_dataset_audit() -> Dict[str, Any]:
    if AUDIT_PATH.exists():
        import json
        return json.loads(AUDIT_PATH.read_text(encoding="utf-8"))
    return run_dataset_audit()


@app.post("/api/datasets/audit")
def refresh_dataset_audit() -> Dict[str, Any]:
    return run_dataset_audit()


@app.post("/api/datasets/analyze")
def analyze_dataset_record(req: AnalyzeRecordRequest) -> Dict[str, Any]:
    try:
        return coordinator.dataset_manager.analyze_physionet_record(
            dataset_id=req.dataset_id,
            record_name=req.record_name,
            duration_sec=req.duration_sec,
            start_sec=req.start_sec,
            invert_polarity=req.invert_polarity,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/analyze-upload")
async def analyze_uploaded_file(
    file: UploadFile = File(...),
    duration_sec: float = Form(default=30.0),
    invert_polarity: bool = Form(default=False),
) -> Dict[str, Any]:
    try:
        content = await file.read()
        return coordinator.dataset_manager.analyze_uploaded_bytes(
            filename=file.filename or "upload.csv",
            content=content,
            duration_sec=duration_sec,
            invert_polarity=invert_polarity,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/datasets/analyze-ad8232")
def analyze_ad8232_capture(req: AnalyzeAD8232Request) -> Dict[str, Any]:
    try:
        return coordinator.dataset_manager.analyze_ad8232_file(
            filename=req.filename,
            duration_sec=req.duration_sec,
            invert_polarity=req.invert_polarity,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/model/performance")
def get_model_performance() -> Dict[str, Any]:
    import json

    audit = json.loads(AUDIT_PATH.read_text(encoding="utf-8")) if AUDIT_PATH.exists() else run_dataset_audit()
    splits = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8")) if SPLIT_MANIFEST_PATH.exists() else None
    hw_val = (
        json.loads(HARDWARE_VALIDATION_PATH.read_text(encoding="utf-8"))
        if HARDWARE_VALIDATION_PATH.exists()
        else None
    )
    return {
        "model_loaded": coordinator.inference_engine.is_loaded,
        "model_version": coordinator.inference_engine.model_version,
        "metrics": coordinator.inference_engine.metrics,
        "model_card": coordinator.inference_engine.model_card,
        "split_manifest_summary": {
            "split_strategy": splits.get("split_strategy"),
            "total_subjects": splits.get("total_subjects"),
            "total_windows": splits.get("total_windows"),
            "splits": {
                sp: {
                    "subject_count": info["subject_count"],
                    "window_count": info["window_count"],
                    "class_distribution": info["class_distribution"],
                    "records": info["records"],
                }
                for sp, info in splits.get("splits", {}).items()
            },
        }
        if splits
        else None,
        "dataset_audit": audit,
        "stage2_registry": get_stage2_registry_status(),
        "ad8232_validation": hw_val,
    }


@app.post("/api/model/reload")
def reload_model() -> Dict[str, Any]:
    loaded = coordinator.inference_engine.reload()
    coordinator.signal_processor.config = coordinator.inference_engine.preprocessing_config
    return {"model_loaded": loaded, "model_version": coordinator.inference_engine.model_version}


@app.post("/api/model/validate-ad8232")
def run_ad8232_validation() -> Dict[str, Any]:
    return validate_ad8232_recordings()


@app.get("/api/model/validation")
def get_validation_proof() -> Dict[str, Any]:
    if VALIDATION_PROOF_PATH.exists():
        return json.loads(VALIDATION_PROOF_PATH.read_text(encoding="utf-8"))
    return generate_validation_proof()


@app.post("/api/model/validation/refresh")
def refresh_validation_proof() -> Dict[str, Any]:
    return generate_validation_proof()


@app.get("/api/ble/status")
def get_ble_status() -> Dict[str, Any]:
    return coordinator.ble_manager.get_status()


@app.post("/api/stream/browser-batch")
async def ingest_browser_batch(req: BrowserBatchRequest) -> Dict[str, Any]:
    """HTTP fallback for Browser Web Serial / Web Bluetooth batches when WebSocket is reconnecting."""
    if req.type == "browser_adc_batch" and req.samples_adc:
        adc_arr = np.asarray(req.samples_adc, dtype=np.float64)
        mv_arr = ad8232_adc_to_mv(adc_arr)
        coordinator.stream_buffer.ingest_samples(
            samples_mv=mv_arr,
            lead_off=bool(req.lead_off),
            raw_adc=adc_arr,
        )
        await coordinator.on_stream_packet()
    elif req.type == "browser_ble_packet" and req.bytes:
        try:
            coordinator.stream_buffer.ingest_packet(bytes(req.bytes))
            await coordinator.on_stream_packet()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return coordinator.get_realtime_state()


@app.post("/api/ble/scan")
async def scan_ble_devices() -> Dict[str, Any]:
    try:
        devices = await coordinator.ble_manager.scan_devices(timeout=4.0)
        return {"devices": devices}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"BLE scan failed: {exc}") from exc


@app.post("/api/ble/connect")
async def connect_ble_device(req: BLEConnectRequest) -> Dict[str, Any]:
    try:
        coordinator.serial_manager.disconnect()
        return await coordinator.ble_manager.connect_device(
            address=req.address,
            device_name=req.device_name,
            sampling_rate_hz=req.sampling_rate_hz,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"BLE connection failed: {exc}") from exc


@app.post("/api/ble/replay")
async def start_ble_replay(req: BLEReplayRequest) -> Dict[str, Any]:
    try:
        coordinator.serial_manager.disconnect()
        return await coordinator.ble_manager.start_recorded_replay(
            source_type=req.source_type,
            dataset_id=req.dataset_id,
            record_name=req.record_name,
            ad8232_file=req.ad8232_file,
        )
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/ble/disconnect")
async def disconnect_ble_device() -> Dict[str, Any]:
    coordinator.serial_manager.disconnect()
    return await coordinator.ble_manager.disconnect()


@app.get("/api/serial/ports")
def list_serial_ports() -> Dict[str, Any]:
    return {
        "ports": SerialManager.list_ports(),
        "status": coordinator.serial_manager.get_status(),
    }


@app.post("/api/serial/connect")
async def connect_serial_port(req: SerialConnectRequest) -> Dict[str, Any]:
    try:
        await coordinator.ble_manager.disconnect()
        coordinator.ble_manager.device_id = f"ESP32_USB_{req.port}"
        coordinator.ble_manager.device_name = f"ESP32 USB ({req.port})"
        coordinator.ble_manager.lead_config = "AD8232 Chest Single-Lead (RA/LA/LL)"
        status = coordinator.serial_manager.connect(
            port=req.port,
            baudrate=req.baudrate,
            sampling_rate_hz=req.sampling_rate_hz,
        )
        return {"serial": status, "stream": coordinator.stream_buffer.get_status()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"USB Serial connection failed: {exc}") from exc


@app.post("/api/serial/disconnect")
def disconnect_serial_port() -> Dict[str, Any]:
    status = coordinator.serial_manager.disconnect()
    coordinator.ble_manager.device_id = None
    coordinator.ble_manager.device_name = None
    return {"serial": status}


@app.post("/api/realtime/save-ad8232-capture")
def save_ad8232_capture(req: SaveAD8232CaptureRequest) -> Dict[str, Any]:
    """Save the live buffered AD8232 ADC samples to data/ad8232_recordings/ for hardware validation."""
    adc_samples = list(coordinator.stream_buffer.raw_adc)
    lo_flags = list(coordinator.stream_buffer.lead_off_flags)
    if len(adc_samples) < 250:
        raise HTTPException(status_code=400, detail="Need at least 1 second (250 samples) in buffer before saving.")

    AD8232_DATA_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = Path(req.filename).name if req.filename else f"ad8232_capture_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    if not safe_name.endswith(".csv"):
        safe_name += ".csv"
    out_path = AD8232_DATA_DIR / safe_name

    lines = [
        f"# fs={int(round(coordinator.stream_buffer.orig_fs))}",
        "# units=adc_12bit",
        f"# lead={coordinator.ble_manager.lead_config}",
        f"# invert_polarity={'true' if coordinator.invert_polarity else 'false'}",
    ]
    if req.ground_truth_label:
        lines.append(f"# label={req.ground_truth_label.strip()}")
    lines.append("adc,lead_off")
    for adc, lo in zip(adc_samples, lo_flags):
        lines.append(f"{int(round(adc))},{1 if lo else 0}")

    out_path.write_text("\n".join(lines), encoding="utf-8")
    return {"saved_file": safe_name, "sample_count": len(adc_samples), "path": str(out_path)}


@app.get("/api/realtime/state")
def get_realtime_state() -> Dict[str, Any]:
    return coordinator.get_realtime_state()


@app.post("/api/realtime/recording/start")
def start_recording(req: RecordingStartRequest) -> Dict[str, Any]:
    try:
        return coordinator.start_recording(req.patient_id, invert_polarity=req.invert_polarity)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/api/realtime/recording/pause")
def pause_recording() -> Dict[str, Any]:
    return coordinator.toggle_pause()


@app.post("/api/realtime/recording/stop")
def stop_recording(req: RecordingStopRequest) -> Dict[str, Any]:
    return coordinator.stop_recording(save=req.save, fallback_patient_id=req.patient_id)


@app.post("/api/stream/browser-session")
async def manage_browser_stream_session(req: BrowserStreamSessionRequest) -> Dict[str, Any]:
    """Start or stop a Browser Web Serial / Web Bluetooth client-relayed ECG session."""
    if req.action == "start":
        coordinator.serial_manager.disconnect()
        await coordinator.ble_manager.disconnect()
        coordinator.stream_buffer.reset(orig_fs=req.sampling_rate_hz)
        coordinator.ble_manager.connection_state = "connected_browser"
        coordinator.ble_manager.source_mode = req.mode
        coordinator.ble_manager.device_id = req.mode
        coordinator.ble_manager.device_name = (
            "Browser Web Serial" if req.mode == "browser_web_serial" else "Browser Web Bluetooth"
        )
        coordinator.ble_manager.lead_config = "AD8232 Chest Single-Lead (RA/LA/LL)"
        coordinator.ble_manager.connected_at = datetime.now(timezone.utc).isoformat()
        coordinator.latest_prediction = None
        coordinator.latest_hr_bpm = 0.0
        coordinator._last_pushed_total_samples = 0
    else:
        coordinator.ble_manager.connection_state = "disconnected"
        coordinator.ble_manager.source_mode = "none"
        coordinator.ble_manager.device_id = None
        coordinator.ble_manager.device_name = None
    return coordinator.ble_manager.get_status()


@app.post("/api/stream/browser-batch")
async def ingest_browser_batch(req: BrowserBatchRequest) -> Dict[str, Any]:
    """HTTP fallback for Browser Web Serial / Web Bluetooth batches when WebSocket is reconnecting."""
    if req.type == "browser_adc_batch" and req.samples_adc:
        adc_arr = np.asarray(req.samples_adc, dtype=np.float64)
        mv_arr = ad8232_adc_to_mv(adc_arr)
        coordinator.stream_buffer.ingest_samples(
            samples_mv=mv_arr,
            lead_off=bool(req.lead_off),
            raw_adc=adc_arr,
        )
        await coordinator.on_stream_packet()
    elif req.type == "browser_ble_packet" and req.bytes:
        try:
            coordinator.stream_buffer.ingest_packet(bytes(req.bytes))
            await coordinator.on_stream_packet()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return coordinator.get_realtime_state()


@app.websocket("/ws/realtime")
async def websocket_realtime(ws: WebSocket) -> None:
    await ws.accept()
    coordinator.ws_clients.add(ws)
    try:
        await ws.send_json({"type": "snapshot", "data": coordinator.get_realtime_state()})
        while True:
            raw_text = await ws.receive_text()
            try:
                msg = json.loads(raw_text)
            except Exception:
                continue
            msg_type = msg.get("type")
            if msg_type == "browser_adc_batch":
                samples_adc = msg.get("samples_adc") or []
                if samples_adc:
                    adc_arr = np.asarray(samples_adc, dtype=np.float64)
                    mv_arr = ad8232_adc_to_mv(adc_arr)
                    coordinator.stream_buffer.ingest_samples(
                        samples_mv=mv_arr,
                        lead_off=bool(msg.get("lead_off", False)),
                        raw_adc=adc_arr,
                    )
                    await coordinator.on_stream_packet()
            elif msg_type == "browser_ble_packet":
                pkt_bytes = msg.get("bytes") or []
                if pkt_bytes:
                    try:
                        coordinator.stream_buffer.ingest_packet(bytes(pkt_bytes))
                        await coordinator.on_stream_packet()
                    except ValueError:
                        pass
    except WebSocketDisconnect:
        coordinator.ws_clients.discard(ws)
    except Exception:
        coordinator.ws_clients.discard(ws)


@app.get("/api/patients")
def list_patients(q: str = "") -> Dict[str, Any]:
    return {"patients": coordinator.patient_manager.list_patients(search=q)}


@app.post("/api/patients")
def create_patient(req: PatientCreateRequest) -> Dict[str, Any]:
    try:
        patient = coordinator.patient_manager.create_or_update_patient(
            patient_id=req.patient_id,
            display_alias=req.display_alias,
            age_group=req.age_group,
            consent_status=req.consent_status,
            notes=req.notes,
            sex=req.sex,
            emergency_contact_name=req.emergency_contact_name,
            emergency_contact_phone=req.emergency_contact_phone,
            emergency_contact_relation=req.emergency_contact_relation,
            clinician_name=req.clinician_name,
        )
        return {"patient": patient}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/patients/{patient_id}/report")
def get_patient_report(patient_id: str, session_id: Optional[str] = None) -> Dict[str, Any]:
    try:
        return coordinator.report_manager.generate_patient_report(
            patient_id=patient_id,
            selected_session_id=session_id,
        )
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/recordings")
def list_recordings(patient_id: Optional[str] = None) -> Dict[str, Any]:
    return {"recordings": coordinator.recording_manager.list_sessions(patient_id=patient_id)}


@app.get("/api/recordings/{session_id}")
def get_recording(session_id: str) -> Dict[str, Any]:
    rec = coordinator.recording_manager.get_session(session_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Recording session not found")
    return rec


@app.get("/api/recordings/{session_id}/report")
def get_recording_report(session_id: str, refresh: bool = False) -> Dict[str, Any]:
    try:
        return coordinator.report_manager.generate_session_report(session_id=session_id, force_refresh=refresh)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/recordings/{session_id}")
def delete_recording(session_id: str) -> Dict[str, Any]:
    deleted = coordinator.recording_manager.delete_session(session_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Recording session not found")
    return {"deleted": True, "session_id": session_id}


@app.get("/api/alerts")
def get_alerts() -> Dict[str, Any]:
    return {"alerts": coordinator.alert_manager.list_alerts()}


@app.post("/api/alerts/clear")
def clear_alerts() -> Dict[str, Any]:
    coordinator.alert_manager.clear()
    return {"cleared": True}


@app.get("/api/emergency/config")
def get_emergency_config() -> Dict[str, Any]:
    return coordinator.emergency_manager.get_config(mask_secrets=True)


@app.post("/api/emergency/config")
def update_emergency_config(req: EmergencyConfigRequest) -> Dict[str, Any]:
    return coordinator.emergency_manager.update_config(req.model_dump())


@app.get("/api/emergency/logs")
def get_emergency_logs(patient_id: Optional[str] = None, limit: int = 50) -> Dict[str, Any]:
    return {"logs": coordinator.emergency_manager.list_logs(patient_id=patient_id, limit=limit)}


@app.post("/api/emergency/trigger")
async def trigger_emergency_alert(req: EmergencyTriggerRequest) -> Dict[str, Any]:
    pid = (req.patient_id or coordinator.recording_patient_id or "UNASSIGNED").strip()
    patient_profile = coordinator.patient_manager.get_patient(pid)
    event = await coordinator.emergency_manager.trigger_emergency(
        patient_id=pid,
        trigger_type=req.trigger_type,
        reason=req.reason,
        hr_bpm=req.hr_bpm or (coordinator.latest_hr_bpm if coordinator.latest_hr_bpm > 0 else None),
        predicted_class=req.predicted_class or (
            coordinator.latest_prediction.get("predicted_class") if coordinator.latest_prediction else None
        ),
        urgency_level=req.urgency_level,
        symptoms=req.symptoms,
        patient_profile=patient_profile,
        is_test=req.is_test,
    )
    coordinator.alert_manager._alerts.appendleft({
        "timestamp": event["timestamp_utc"],
        "elapsed_sec": round(coordinator._elapsed_sec(), 2),
        "severity": "emergency",
        "category": "emergency_escalation",
        "title": f"EMERGENCY ALERT ({'TEST' if req.is_test else req.trigger_type})",
        "message": f"Patient {pid}: {req.reason}",
        "predicted_class": event.get("predicted_class") or "emergency_sos",
        "confidence": 1.0,
        "sqi_score": 1.0,
        "source": "emergency_dispatch",
    })
    if coordinator.ws_clients:
        for ws in list(coordinator.ws_clients):
            try:
                await ws.send_json({"type": "emergency_alert", "event": event})
            except Exception:
                coordinator.ws_clients.discard(ws)
    return {"event": event}


@app.post("/api/emergency/test")
async def test_emergency_alert() -> Dict[str, Any]:
    pid = coordinator.recording_patient_id or "TEST-PATIENT"
    patient_profile = coordinator.patient_manager.get_patient(pid)
    event = await coordinator.emergency_manager.trigger_emergency(
        patient_id=pid,
        trigger_type="test_alert",
        reason="Simulated Emergency Cardiac Alert Test (no real medical emergency)",
        hr_bpm=coordinator.latest_hr_bpm if coordinator.latest_hr_bpm > 0 else 162.0,
        predicted_class="ventricular_tachycardia",
        urgency_level="emergency_warning",
        symptoms=["Simulated test drill"],
        patient_profile=patient_profile,
        is_test=True,
    )
    return {"event": event}


@app.post("/api/emergency/{alert_id}/acknowledge")
def acknowledge_emergency_alert(alert_id: str) -> Dict[str, Any]:
    updated = coordinator.emergency_manager.acknowledge_alert(alert_id)
    if updated is None:
        raise HTTPException(status_code=404, detail="Emergency alert not found")
    return {"event": updated}


@app.post("/api/emergency/logs/clear")
def clear_emergency_logs() -> Dict[str, Any]:
    coordinator.emergency_manager.clear_logs()
    return {"cleared": True}


@app.get("/api/pacemaker-sim")
def get_pacemaker_sim() -> Dict[str, Any]:
    return coordinator.pacemaker_sim.get_state()


@app.post("/api/pacemaker-sim/toggle")
def toggle_pacemaker_sim(req: PacemakerToggleRequest) -> Dict[str, Any]:
    return coordinator.pacemaker_sim.set_enabled(req.enabled)


@app.post("/api/pacemaker-sim/trigger")
def trigger_pacemaker_sim(req: PacemakerTriggerRequest) -> Dict[str, Any]:
    try:
        return coordinator.pacemaker_sim.trigger_demo_event(req.label)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.get("/api/settings")
def get_settings() -> Dict[str, Any]:
    return {
        "preprocessing": coordinator.signal_processor.config.to_dict(),
        "invert_polarity": coordinator.invert_polarity,
        "gatt_spec": coordinator.ble_manager.get_status()["gatt_spec"],
    }


@app.post("/api/settings")
def update_settings(req: SettingsUpdateRequest) -> Dict[str, Any]:
    cfg = coordinator.signal_processor.update_config(
        notch_freq_hz=req.notch_freq_hz,
        apply_notch=req.apply_notch,
    )
    if req.invert_polarity is not None:
        coordinator.invert_polarity = bool(req.invert_polarity)
    return {
        "preprocessing": cfg.to_dict(),
        "invert_polarity": coordinator.invert_polarity,
    }


if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")

    @app.get("/")
    def serve_index() -> FileResponse:
        return FileResponse(str(FRONTEND_DIR / "index.html"))
