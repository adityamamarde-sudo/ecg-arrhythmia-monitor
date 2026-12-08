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
        sex: str = "unspecified",
        emergency_contact_name: str = "",
        emergency_contact_phone: str = "",
        emergency_contact_relation: str = "",
        clinician_name: str = "",
    ) -> Dict[str, Any]:
        pid = patient_id.strip()
        if not pid:
            raise ValueError("patient_id is required")

        rows = self._read_all()
        now = datetime.now(timezone.utc).isoformat()
        existing = next((r for r in rows if r.get("patient_id") == pid), None)
        if existing is not None:
            existing["display_alias"] = display_alias.strip() or existing.get("display_alias", pid)
            existing["age_group"] = age_group.strip() or existing.get("age_group", "unspecified")
            existing["consent_status"] = consent_status.strip() or existing.get("consent_status", "research_consent_confirmed")
            existing["notes"] = notes.strip()
            existing["sex"] = sex.strip() or existing.get("sex", "unspecified")
            if emergency_contact_name.strip():
                existing["emergency_contact_name"] = emergency_contact_name.strip()
            else:
                existing.setdefault("emergency_contact_name", "")
            if emergency_contact_phone.strip():
                existing["emergency_contact_phone"] = emergency_contact_phone.strip()
            else:
                existing.setdefault("emergency_contact_phone", "")
            if emergency_contact_relation.strip():
                existing["emergency_contact_relation"] = emergency_contact_relation.strip()
            else:
                existing.setdefault("emergency_contact_relation", "")
            if clinician_name.strip():
                existing["clinician_name"] = clinician_name.strip()
            else:
                existing.setdefault("clinician_name", "")
            existing["updated_at"] = now
            self._write_all(rows)
            return existing

        entry = {
            "patient_id": pid,
            "display_alias": display_alias.strip() or pid,
            "age_group": age_group.strip() or "unspecified",
            "sex": sex.strip() or "unspecified",
            "consent_status": consent_status.strip() or "research_consent_confirmed",
            "notes": notes.strip(),
            "emergency_contact_name": emergency_contact_name.strip(),
            "emergency_contact_phone": emergency_contact_phone.strip(),
            "emergency_contact_relation": emergency_contact_relation.strip(),
            "clinician_name": clinician_name.strip(),
            "created_at": now,
            "updated_at": now,
        }
        rows.append(entry)
        self._write_all(rows)
        return entry
