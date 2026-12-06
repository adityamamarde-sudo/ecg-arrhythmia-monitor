"""Pacemaker Connection — STRICTLY SIMULATION ONLY.

Demonstrates how a pacing event marker might be visualized in software.
Contains NO BLE pacemaker discovery, NO manufacturer protocol, NO real pacemaker
commands, and NO electrical stimulation or connection to any person.
"""

from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict


class PacemakerSimulator:
    """Synthetic visual-only pacing demonstration panel."""

    BANNER = "SIMULATION ONLY — NOT CONNECTED TO A MEDICAL PACEMAKER"
    DISCLAIMER = (
        "No electrical stimulation is generated or delivered. This panel does not "
        "communicate with or control an implanted pacemaker. Real pacemakers "
        "independently sense cardiac activity and make pacing decisions using their "
        "own validated implanted circuitry."
    )

    def __init__(self) -> None:
        self.enabled: bool = False
        self.last_event_time: str | None = None
        self.status: str = "Simulation disabled"
        self.events: Deque[Dict[str, Any]] = deque(maxlen=40)

    def set_enabled(self, enabled: bool) -> Dict[str, Any]:
        self.enabled = bool(enabled)
        if not self.enabled:
            self.status = "Simulation disabled"
        elif self.events:
            self.status = "No simulated event"
        else:
            self.status = "No simulated event"
        return self.get_state()

    def trigger_demo_event(self, label: str = "Synthetic demo pacing marker") -> Dict[str, Any]:
        """Trigger a synthetic software-only demo pacing event marker."""
        if not self.enabled:
            raise ValueError("Enable pacing simulation before triggering a demo event.")
        now = datetime.now(timezone.utc).isoformat()
        self.last_event_time = now
        self.status = "Simulated pacing event"
        self.events.appendleft({
            "timestamp": now,
            "event_type": "simulated_pacing_event_shown",
            "message": f"Simulated pacing event shown ({label}) — synthetic demo data only.",
            "synthetic_only": True,
        })
        return self.get_state()

    def clear_active_event(self) -> Dict[str, Any]:
        self.status = "Simulation disabled" if not self.enabled else "No simulated event"
        return self.get_state()

    def get_state(self) -> Dict[str, Any]:
        return {
            "banner": self.BANNER,
            "disclaimer": self.DISCLAIMER,
            "enabled": self.enabled,
            "status": self.status,
            "last_event_time": self.last_event_time,
            "events": list(self.events),
            "hardware_control_capable": False,
        }
