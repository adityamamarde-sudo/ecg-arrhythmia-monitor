"""Privacy-conscious patient profile management (minimal demographic fields only)."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from ml.config import PROJECT_ROOT

STORAGE_DIR = PROJECT_ROOT / "data" / "app_storage"
PATIENTS_FILE = STORAGE_DIR / "patients.json"


class PatientManager:
    """Stores and retrieves minimal patient profiles using unique patient IDs."""

    def __init__(self, file_path: Path = PATIENTS_FILE) -> None:
        self.file_path = file_path
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.file_path.exists():
            self.file_path.write_text("[]", encoding="utf-8")

    def _read_all(self) -> List[Dict[str, Any]]:
        try:
            data = json.loads(self.file_path.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _write_all(self, rows: List[Dict[str, Any]]) -> None:
        self.file_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")

    def list_patients(self, search: str = "") -> List[Dict[str, Any]]:
        rows = self._read_all()
        q = search.strip().lower()
        if not q:
            return rows
        return [
            r
            for r in rows
            if q in str(r.get("patient_id", "")).lower()
            or q in str(r.get("display_alias", "")).lower()
        ]

    def get_patient(self, patient_id: str) -> Optional[Dict[str, Any]]:
        for r in self._read_all():
            if r.get("patient_id") == patient_id:
                return r
        return None

    def create_or_update_patient(
        self,
        patient_id: str,
        display_alias: str,
        age_group: str = "unspecified",
        consent_status: str = "research_consent_confirmed",
        notes: str = "",
    ) -> Dict[str, Any]:
        pid = patient_id.strip()
        if not pid:
            raise ValueError("patient_id is required")

        rows = self._read_all()
        now = datetime.now(timezone.utc).isoformat()
        existing = next((r for r in rows if r.get("patient_id") == pid), None)
        if existing is not None:
            existing["display_alias"] = display_alias.strip() or existing["display_alias"]
            existing["age_group"] = age_group.strip() or existing["age_group"]
            existing["consent_status"] = consent_status.strip() or existing["consent_status"]
            existing["notes"] = notes.strip()
            existing["updated_at"] = now
            self._write_all(rows)
            return existing

        entry = {
            "patient_id": pid,
            "display_alias": display_alias.strip() or pid,
            "age_group": age_group.strip() or "unspecified",
            "consent_status": consent_status.strip() or "research_consent_confirmed",
            "notes": notes.strip(),
            "created_at": now,
            "updated_at": now,
        }
        rows.append(entry)
        self._write_all(rows)
        return entry
