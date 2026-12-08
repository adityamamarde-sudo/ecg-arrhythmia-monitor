"""Emergency cardiac alert evaluation, persistent escalation log, and multi-channel dispatch.

Clinical Honesty & Safety:
- Single-lead ECG screening cannot definitively diagnose myocardial infarction (heart attack).
- However, this module automatically escalates critical life-threatening findings
  (Ventricular Fibrillation, Ventricular Tachycardia, extreme HR >= 150 or < 38 BPM,
  or emergency_warning urgency) AND provides a manual Heart Attack / Chest Pain SOS trigger.
- Supports local audible/visual alarm, browser tel:/sms: call links, generic JSON Webhook
  POST (ntfy.sh, Slack, hospital paging endpoint, Twilio Studio), and optional Twilio
  REST Voice Call + SMS dispatch.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import urllib.parse
import uuid
from xml.sax.saxutils import escape as xml_escape

import httpx

from ml.config import PROJECT_ROOT

STORAGE_DIR = PROJECT_ROOT / "data" / "app_storage"
EMERGENCY_CONFIG_FILE = STORAGE_DIR / "emergency_config.json"
EMERGENCY_LOG_FILE = STORAGE_DIR / "emergency_log.json"

DEFAULT_EMERGENCY_CONFIG: Dict[str, Any] = {
    "enabled": True,
    "auto_trigger_on_critical": True,
    "countdown_seconds": 10,
    "cooldown_seconds": 60,
    "emergency_services_number": "112",
    "primary_contact_name": "",
    "primary_contact_phone": "",
    "secondary_contact_phone": "",
    "webhook_url": "",
    "twilio_account_sid": "",
    "twilio_auth_token": "",
    "twilio_from_number": "",
    "twilio_enable_voice_call": True,
    "twilio_enable_sms": True,
    "enable_audio_siren": True,
    "enable_browser_notification": True,
}


def _sanitize_phone(raw: str) -> str:
    return "".join(ch for ch in (raw or "").strip() if ch.isdigit() or ch == "+")


class EmergencyManager:
    """Manages emergency alert configuration, critical rhythm detection, and call/alert dispatch."""

    def __init__(
        self,
        config_path: Path = EMERGENCY_CONFIG_FILE,
        log_path: Path = EMERGENCY_LOG_FILE,
    ) -> None:
        self.config_path = config_path
        self.log_path = log_path
        self.config_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.config_path.exists():
            self.config_path.write_text(json.dumps(DEFAULT_EMERGENCY_CONFIG, indent=2), encoding="utf-8")
        if not self.log_path.exists():
            self.log_path.write_text("[]", encoding="utf-8")
        self._last_auto_trigger_monotonic: float = 0.0

    def _read_config_raw(self) -> Dict[str, Any]:
        try:
            data = json.loads(self.config_path.read_text(encoding="utf-8"))
            merged = dict(DEFAULT_EMERGENCY_CONFIG)
            if isinstance(data, dict):
                merged.update(data)
            return merged
        except Exception:
            return dict(DEFAULT_EMERGENCY_CONFIG)

    def get_config(self, mask_secrets: bool = True) -> Dict[str, Any]:
        cfg = self._read_config_raw()
        if mask_secrets:
            token = str(cfg.get("twilio_auth_token") or "")
            cfg["twilio_auth_token_configured"] = bool(token)
            cfg["twilio_auth_token"] = "********" if token else ""
        return cfg

    def update_config(self, updates: Dict[str, Any]) -> Dict[str, Any]:
        cfg = self._read_config_raw()
        for key in DEFAULT_EMERGENCY_CONFIG:
            if key not in updates or updates[key] is None:
                continue
            val = updates[key]
            if key == "twilio_auth_token":
                if isinstance(val, str) and val.strip() in ("", "********"):
                    if val.strip() == "":
                        cfg[key] = ""
                    continue
                cfg[key] = str(val).strip()
            elif key in ("countdown_seconds", "cooldown_seconds"):
                cfg[key] = max(0, min(120, int(val)))
            elif key in (
                "enabled",
                "auto_trigger_on_critical",
                "twilio_enable_voice_call",
                "twilio_enable_sms",
                "enable_audio_siren",
                "enable_browser_notification",
            ):
                cfg[key] = bool(val)
            else:
                cfg[key] = str(val).strip()

        self.config_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
        return self.get_config(mask_secrets=True)

    def _read_logs(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.log_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_logs(self, rows: List[Dict[str, Any]]) -> None:
        self.log_path.write_text(json.dumps(rows[:300], indent=2), encoding="utf-8")

    def list_logs(self, patient_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        rows = self._read_logs()
        if patient_id:
            rows = [r for r in rows if r.get("patient_id") == patient_id]
        return rows[:limit]

    def evaluate_prediction_for_emergency(
        self,
        prediction: Dict[str, Any],
        patient_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Check whether a live window prediction represents a critical cardiac emergency."""
        cfg = self._read_config_raw()
        if not cfg.get("enabled") or not cfg.get("auto_trigger_on_critical"):
            return None

        sqi = prediction.get("sqi") or {}
        if not sqi.get("is_acceptable", False):
            return None

        guidance = prediction.get("guidance") or {}
        urgency_level = (guidance.get("urgency") or {}).get("level", "")
        stage2_targets = [f.get("target") for f in (prediction.get("stage2_findings") or []) if f.get("target")]
        hr_bpm = float(prediction.get("hr_bpm") or 0.0)
        pred_class = str(prediction.get("predicted_class") or "")

        reasons: List[str] = []
        if "ventricular_fibrillation" in stage2_targets:
            reasons.append("Possible Ventricular Fibrillation (VF) pattern detected")
        if "ventricular_tachycardia" in stage2_targets:
            reasons.append("Possible Ventricular Tachycardia (VT) pattern detected")
        if hr_bpm > 0 and hr_bpm >= 150.0:
            reasons.append(f"Extreme tachycardia ({hr_bpm:.0f} BPM >= 150 BPM)")
        elif 0 < hr_bpm < 38.0:
            reasons.append(f"Extreme bradycardia ({hr_bpm:.0f} BPM < 38 BPM)")
        if urgency_level == "emergency_warning" and not reasons:
            reasons.append("Critical rhythm urgency flagged (Emergency Warning)")

        if not reasons:
            return None

        now_mono = time.monotonic()
        cooldown = float(cfg.get("cooldown_seconds", 60))
        if self._last_auto_trigger_monotonic > 0 and (now_mono - self._last_auto_trigger_monotonic) < cooldown:
            return None

        self._last_auto_trigger_monotonic = now_mono
        return {
            "should_alert": True,
            "trigger_type": "auto_critical_rhythm",
            "patient_id": patient_id or "UNASSIGNED",
            "predicted_class": pred_class,
            "display_name": prediction.get("display_name", pred_class),
            "hr_bpm": round(hr_bpm, 1) if hr_bpm else None,
            "urgency_level": urgency_level or "emergency_warning",
            "reason": "; ".join(reasons),
            "countdown_seconds": int(cfg.get("countdown_seconds", 10)),
            "config": self.get_config(mask_secrets=True),
        }

    def build_call_links(
        self,
        patient_profile: Optional[Dict[str, Any]] = None,
        reason: str = "Critical cardiac emergency alert",
        hr_bpm: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Build tel: and sms: action links using patient emergency contact or global config."""
        cfg = self._read_config_raw()
        contact_name = (
            (patient_profile or {}).get("emergency_contact_name")
            or cfg.get("primary_contact_name")
            or "Emergency Contact"
        )
        contact_phone = _sanitize_phone(
            (patient_profile or {}).get("emergency_contact_phone")
            or cfg.get("primary_contact_phone")
            or ""
        )
        secondary_phone = _sanitize_phone(cfg.get("secondary_contact_phone") or "")
        ems_number = _sanitize_phone(cfg.get("emergency_services_number") or "112") or "112"

        pid = (patient_profile or {}).get("patient_id") or "Unknown"
        hr_part = f" HR: {hr_bpm:.0f} BPM." if hr_bpm else ""
        sms_body = (
            f"CARDIAC EMERGENCY ALERT (CardioScreen Lab): Patient {pid}.{hr_part} "
            f"Reason: {reason}. Please check immediately or call emergency services ({ems_number})."
        )
        encoded_sms = urllib.parse.quote(sms_body)

        return {
            "contact_name": contact_name,
            "contact_phone": contact_phone,
            "secondary_phone": secondary_phone,
            "emergency_services_number": ems_number,
            "tel_contact_uri": f"tel:{contact_phone}" if contact_phone else None,
            "tel_secondary_uri": f"tel:{secondary_phone}" if secondary_phone else None,
            "tel_ems_uri": f"tel:{ems_number}",
            "sms_contact_uri": f"sms:{contact_phone}?body={encoded_sms}" if contact_phone else None,
            "sms_body": sms_body,
        }

    async def trigger_emergency(
        self,
        patient_id: str,
        trigger_type: str,
        reason: str,
        hr_bpm: Optional[float] = None,
        predicted_class: Optional[str] = None,
        urgency_level: str = "emergency_warning",
        symptoms: Optional[List[str]] = None,
        patient_profile: Optional[Dict[str, Any]] = None,
        is_test: bool = False,
    ) -> Dict[str, Any]:
        """Record an emergency event and dispatch configured webhook / Twilio / call links."""
        cfg = self._read_config_raw()
        now_utc = datetime.now(timezone.utc).isoformat()
        alert_id = f"emg_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        links = self.build_call_links(patient_profile=patient_profile, reason=reason, hr_bpm=hr_bpm)

        channels_attempted: List[str] = ["local_alarm_and_log"]
        delivery_results: Dict[str, Any] = {
            "local_alarm_and_log": {"status": "recorded", "timestamp_utc": now_utc}
        }

        payload = {
            "alert_id": alert_id,
            "is_test": is_test,
            "timestamp_utc": now_utc,
            "patient_id": patient_id,
            "trigger_type": trigger_type,
            "urgency_level": urgency_level,
            "reason": reason,
            "predicted_class": predicted_class,
            "hr_bpm": hr_bpm,
            "symptoms": symptoms or [],
            "contact_phone": links["contact_phone"],
            "emergency_services_number": links["emergency_services_number"],
            "disclaimer": "Automated screening / SOS alert. Seek immediate emergency medical evaluation.",
        }

        # 1. Webhook dispatch (works with ntfy.sh, Slack, Twilio Studio, custom hospital API)
        webhook_url = str(cfg.get("webhook_url") or "").strip()
        if webhook_url:
            channels_attempted.append("webhook")
            try:
                async with httpx.AsyncClient(timeout=5.0) as client:
                    resp = await client.post(webhook_url, json=payload)
                delivery_results["webhook"] = {
                    "status": "sent" if resp.status_code < 400 else "http_error",
                    "status_code": resp.status_code,
                    "url": webhook_url,
                }
            except Exception as exc:
                delivery_results["webhook"] = {"status": "failed", "error": str(exc)}

        # 2. Optional Twilio SMS & Voice Call dispatch
        sid = str(cfg.get("twilio_account_sid") or "").strip()
        token = str(cfg.get("twilio_auth_token") or "").strip()
        from_num = _sanitize_phone(str(cfg.get("twilio_from_number") or ""))
        to_num = links["contact_phone"]

        if sid and token and from_num and to_num:
            base_url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}"
            if cfg.get("twilio_enable_sms", True):
                channels_attempted.append("twilio_sms")
                try:
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        resp = await client.post(
                            f"{base_url}/Messages.json",
                            auth=(sid, token),
                            data={"To": to_num, "From": from_num, "Body": links["sms_body"]},
                        )
                    body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    delivery_results["twilio_sms"] = {
                        "status": "sent" if resp.status_code < 400 else "failed",
                        "status_code": resp.status_code,
                        "sid": body.get("sid"),
                    }
                except Exception as exc:
                    delivery_results["twilio_sms"] = {"status": "failed", "error": str(exc)}

            if cfg.get("twilio_enable_voice_call", True):
                channels_attempted.append("twilio_voice_call")
                spoken = xml_escape(
                    f"Urgent cardiac emergency alert from CardioScreen Lab. "
                    f"Patient {patient_id}. {reason}. "
                    + (f"Heart rate {hr_bpm:.0f} beats per minute. " if hr_bpm else "")
                    + "Please check the patient immediately or contact emergency services."
                )
                twiml = f"<Response><Say voice='alice' loop='2'>{spoken}</Say></Response>"
                try:
                    async with httpx.AsyncClient(timeout=6.0) as client:
                        resp = await client.post(
                            f"{base_url}/Calls.json",
                            auth=(sid, token),
                            data={"To": to_num, "From": from_num, "Twiml": twiml},
                        )
                    body = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
                    delivery_results["twilio_voice_call"] = {
                        "status": "initiated" if resp.status_code < 400 else "failed",
                        "status_code": resp.status_code,
                        "sid": body.get("sid"),
                    }
                except Exception as exc:
                    delivery_results["twilio_voice_call"] = {"status": "failed", "error": str(exc)}

        event = {
            "alert_id": alert_id,
            "timestamp_utc": now_utc,
            "patient_id": patient_id,
            "trigger_type": trigger_type,
            "is_test": is_test,
            "urgency_level": urgency_level,
            "predicted_class": predicted_class,
            "hr_bpm": hr_bpm,
            "reason": reason,
            "symptoms": symptoms or [],
            "channels_attempted": channels_attempted,
            "delivery_results": delivery_results,
            "call_links": links,
            "acknowledged": False,
            "acknowledged_at_utc": None,
        }

        logs = self._read_logs()
        logs.insert(0, event)
        self._write_logs(logs)
        return event

    def acknowledge_alert(self, alert_id: str) -> Optional[Dict[str, Any]]:
        logs = self._read_logs()
        for item in logs:
            if item.get("alert_id") == alert_id:
                item["acknowledged"] = True
                item["acknowledged_at_utc"] = datetime.now(timezone.utc).isoformat()
                self._write_logs(logs)
                return item
        return None

    def clear_logs(self) -> None:
        self._write_logs([])
