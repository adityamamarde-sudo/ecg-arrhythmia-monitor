"""Conservative screening alert manager (never diagnostic claims)."""

from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List

from ml.config import STAGE1_DISPLAY_NAMES, UNCERTAIN_LABEL


class AlertManager:
    """Generates conservative screening alerts and timeline markers."""

    def __init__(self, max_alerts: int = 100) -> None:
        self._alerts: Deque[Dict[str, Any]] = deque(maxlen=max_alerts)

    def evaluate_prediction(
        self,
        prediction: Dict[str, Any],
        elapsed_sec: float,
        source: str = "live",
    ) -> Dict[str, Any] | None:
        """Create a conservative screening alert if an abnormal or degraded pattern occurs."""
        pred = prediction.get("predicted_class", UNCERTAIN_LABEL)
        sqi = prediction.get("sqi", {})
        sqi_score = float(sqi.get("score", 0.0))
        conf = float(prediction.get("confidence", 0.0))
        now = datetime.now(timezone.utc).isoformat()

        alert: Dict[str, Any] | None = None
        if not sqi.get("is_acceptable", False):
            alert = {
                "timestamp": now,
                "elapsed_sec": round(elapsed_sec, 2),
                "severity": "warning",
                "category": "signal_quality",
                "title": "Signal Quality / Lead Check Screening Alert",
                "message": (
                    f"Low signal quality (SQI={sqi_score:.2f}): "
                    + ("; ".join(sqi.get("reasons", [])) or "Check RA/LA/LL electrodes.")
                ),
                "predicted_class": pred,
                "confidence": conf,
                "sqi_score": sqi_score,
                "source": source,
            }
        elif pred == UNCERTAIN_LABEL:
            alert = {
                "timestamp": now,
                "elapsed_sec": round(elapsed_sec, 2),
                "severity": "warning",
                "category": "uncertain_pattern",
                "title": "Screening Alert: Unclassified – clinical review required",
                "message": prediction.get("reason", "Uncertain rhythm pattern; requires clinical review."),
                "predicted_class": pred,
                "confidence": conf,
                "sqi_score": sqi_score,
                "source": source,
            }
        elif pred in ("atrial_fibrillation", "pvc", "sv_ectopic", "other_abnormal"):
            disp = STAGE1_DISPLAY_NAMES.get(pred, pred)
            alert = {
                "timestamp": now,
                "elapsed_sec": round(elapsed_sec, 2),
                "severity": "screening_flag",
                "category": "abnormal_pattern",
                "title": f"Abnormal pattern detected — screening alert ({disp})",
                "message": (
                    f"Screening prototype flagged '{disp}' (confidence {conf:.1%}, SQI {sqi_score:.2f}). "
                    "Not a medical diagnosis; clinical review required."
                ),
                "predicted_class": pred,
                "confidence": conf,
                "sqi_score": sqi_score,
                "source": source,
            }

        if alert is not None:
            self._alerts.appendleft(alert)
        return alert

    def list_alerts(self, limit: int = 30) -> List[Dict[str, Any]]:
        return list(self._alerts)[:limit]

    def clear(self) -> None:
        self._alerts.clear()
