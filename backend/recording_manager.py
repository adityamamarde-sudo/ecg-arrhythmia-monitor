"""Session recording storage matching Section 10 Data Model."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import uuid

from ml.config import PROJECT_ROOT

RECORDINGS_DIR = PROJECT_ROOT / "data" / "app_storage" / "recordings"


class RecordingManager:
    """Saves, reopens, exports, and deletes real-time ECG monitoring sessions."""

    def __init__(self, recordings_dir: Path = RECORDINGS_DIR) -> None:
        self.recordings_dir = recordings_dir
        self.recordings_dir.mkdir(parents=True, exist_ok=True)

    def save_session(
        self,
        patient_id: str,
        device_id: str,
        start_timestamp: str,
        end_timestamp: str,
        sampling_frequency: float,
        lead_configuration: str,
        samples_mv: List[float],
        sqi_indicators: List[Dict[str, Any]],
        model_version: str,
        events: List[Dict[str, Any]],
        warnings: List[Dict[str, Any]],
        missing_data_indicators: Dict[str, Any],
        dominant_class: str,
        mean_confidence: float,
        source_mode: str = "live_ble",
        latest_measurements: Optional[Dict[str, Any]] = None,
        latest_explanation: Optional[Dict[str, Any]] = None,
        latest_guidance: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        session_id = f"rec_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        payload = {
            "session_id": session_id,
            "patient_id": patient_id,
            "device_id": device_id,
            "source_mode": source_mode,
            "start_timestamp": start_timestamp,
            "end_timestamp": end_timestamp,
            "duration_sec": round(len(samples_mv) / max(float(sampling_frequency), 1.0), 2),
            "sampling_frequency": sampling_frequency,
            "lead_configuration": lead_configuration,
            "sample_count": len(samples_mv),
            "samples_mv": [round(float(x), 5) for x in samples_mv],
            "sqi_indicators": sqi_indicators,
            "model_version": model_version,
            "dominant_class": dominant_class,
            "mean_confidence": round(float(mean_confidence), 4),
            "latest_measurements": latest_measurements,
            "latest_explanation": latest_explanation,
            "latest_guidance": latest_guidance,
            "events": events,
            "warnings": warnings,
            "missing_data_indicators": missing_data_indicators,
            "saved_at_utc": datetime.now(timezone.utc).isoformat(),
            "disclaimer": "Educational/research screening prototype — not a clinical diagnosis.",
        }
        out_path = self.recordings_dir / f"{session_id}.json"
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return payload

    def list_sessions(self, patient_id: Optional[str] = None) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for path in sorted(self.recordings_dir.glob("*.json"), reverse=True):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if patient_id and data.get("patient_id") != patient_id:
                continue
            items.append({
                "session_id": data.get("session_id"),
                "patient_id": data.get("patient_id"),
                "device_id": data.get("device_id"),
                "source_mode": data.get("source_mode"),
                "start_timestamp": data.get("start_timestamp"),
                "end_timestamp": data.get("end_timestamp"),
                "duration_sec": data.get("duration_sec"),
                "sampling_frequency": data.get("sampling_frequency"),
                "lead_configuration": data.get("lead_configuration"),
                "dominant_class": data.get("dominant_class"),
                "mean_confidence": data.get("mean_confidence"),
                "model_version": data.get("model_version"),
                "event_count": len(data.get("events", [])),
            })
        return items

    def get_session(self, session_id: str) -> Optional[Dict[str, Any]]:
        safe_id = Path(session_id).name
        fpath = self.recordings_dir / f"{safe_id}.json"
        if not fpath.exists():
            return None
        return json.loads(fpath.read_text(encoding="utf-8"))

    def delete_session(self, session_id: str) -> bool:
        safe_id = Path(session_id).name
        fpath = self.recordings_dir / f"{safe_id}.json"
        if not fpath.exists():
            return False
        fpath.unlink()
        return True
