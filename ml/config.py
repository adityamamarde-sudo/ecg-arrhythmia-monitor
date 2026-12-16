"""Central configuration for offline training, preprocessing parity, and inference thresholds."""

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "physionet"
AD8232_DATA_DIR = PROJECT_ROOT / "data" / "ad8232_recordings"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models"
STAGE1_MODEL_DIR = MODELS_DIR / "stage1_v1"
STAGE2_MODEL_DIR = MODELS_DIR / "stage2_v1"
AUDIT_PATH = ARTIFACTS_DIR / "dataset_audit.json"
SPLIT_MANIFEST_PATH = ARTIFACTS_DIR / "split_manifest.json"
HARDWARE_VALIDATION_PATH = ARTIFACTS_DIR / "ad8232_validation.json"

STAGE1_CLASSES: List[str] = [
    "normal_rhythm",
    "atrial_fibrillation",
    "pvc",
    "sv_ectopic",
    "other_abnormal",
    "noisy_signal",
]

STAGE1_DISPLAY_NAMES: Dict[str, str] = {
    "normal_rhythm": "Pattern consistent with normal sinus rhythm",
    "atrial_fibrillation": "Possible Atrial Fibrillation (AF)",
    "pvc": "Possible PVC – Premature Ventricular Contraction",
    "sv_ectopic": "Possible PAC / Supraventricular Ectopic Beats",
    "other_abnormal": "Abnormal rhythm detected – specific type uncertain",
    "noisy_signal": "Motion / Signal Artifact — Unreliable ECG (reacquire signal)",
}

UNCERTAIN_LABEL = "Unclassified – clinical review required"
POOR_QUALITY_LABEL = "Motion / Signal Artifact — Unreliable ECG (reacquire signal)"
UNCERTAIN_ABNORMAL_LABEL = "Abnormal rhythm detected – specific type uncertain"

STAGE2_TARGETS: List[str] = [
    "atrial_flutter",
    "ventricular_tachycardia",
    "ventricular_fibrillation",
    "bradycardia_tachycardia",
]

STAGE2_DISPLAY_NAMES: Dict[str, str] = {
    "atrial_flutter": "Atrial Flutter (Stage 2)",
    "ventricular_tachycardia": "Ventricular Tachycardia (Stage 2)",
    "ventricular_fibrillation": "Ventricular Fibrillation (Stage 2)",
    "bradycardia_tachycardia": "Bradycardia / Tachycardia Pattern (Stage 2)",
}


@dataclass(frozen=True)
class PreprocessingConfig:
    """Shared preprocessing parameters used identically in training and live inference."""

    target_fs: int = 250
    window_seconds: float = 5.0
    step_seconds: float = 2.5
    bandpass_low_hz: float = 0.5
    bandpass_high_hz: float = 40.0
    filter_order: int = 4
    notch_freq_hz: float = 50.0
    notch_q: float = 30.0
    apply_notch: bool = True
    normalize_mode: str = "robust_zscore"
    min_sqi_score: float = 0.45
    confidence_threshold: float = 0.52
    confidence_margin_threshold: float = 0.10
    max_normalized_entropy: float = 0.85

    @property
    def window_samples(self) -> int:
        return int(round(self.target_fs * self.window_seconds))

    @property
    def step_samples(self) -> int:
        return int(round(self.target_fs * self.step_seconds))

    def to_dict(self) -> dict:
        data = asdict(self)
        data["window_samples"] = self.window_samples
        data["step_samples"] = self.step_samples
        return data


DEFAULT_PREPROCESSING = PreprocessingConfig()

# Preferred single-lead channel priorities when multiple channels exist in a WFDB record.
# Ordered to align best with bipolar limb lead configurations (Lead I / Lead II / MLII).
PREFERRED_SINGLE_LEAD_CHANNELS: List[str] = [
    "MLII",
    "II",
    "ECG1",
    "ECG",
    "I",
    "MLI",
    "V1",
    "V2",
    "V5",
    "ECG2",
]
