"""Modular Stage 2 rhythm classifier registry and training harness.

Enables incremental addition of specialized Stage 2 heads:
- atrial_flutter
- ventricular_tachycardia
- ventricular_fibrillation
- bradycardia_tachycardia

Each Stage 2 head reuses the exact same ``PreprocessingConfig``, ``extract_window_features``,
and patient-wise ``split_manifest.json`` so Stage 1 does not have to be rewritten.
"""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from ml.config import (
    DATA_DIR,
    DEFAULT_PREPROCESSING,
    PreprocessingConfig,
    SPLIT_MANIFEST_PATH,
    STAGE2_DISPLAY_NAMES,
    STAGE2_MODEL_DIR,
    STAGE2_TARGETS,
)
from ml.datasets import DATASET_REGISTRY, get_dataset_dir
from ml.evaluate import compute_classification_report
from ml.features import FEATURE_NAMES, extract_window_features, features_dict_to_vector
from ml.splits import create_patient_wise_splits
from ml.wfdb_loader import discover_records, extract_labeled_windows, load_wfdb_record


@dataclass(frozen=True)
class Stage2ClassifierSpec:
    """Specification for a modular Stage 2 rhythm classifier head."""

    target_name: str
    display_name: str
    positive_sources: Tuple[str, ...]
    description: str
    min_positive_windows: int = 10


STAGE2_REGISTRY: Dict[str, Stage2ClassifierSpec] = {
    "atrial_flutter": Stage2ClassifierSpec(
        target_name="atrial_flutter",
        display_name=STAGE2_DISPLAY_NAMES["atrial_flutter"],
        positive_sources=("mitdb", "afdb"),
        description="Detects verified (AFL rhythm segments vs non-flutter ECG windows.",
    ),
    "ventricular_tachycardia": Stage2ClassifierSpec(
        target_name="ventricular_tachycardia",
        display_name=STAGE2_DISPLAY_NAMES["ventricular_tachycardia"],
        positive_sources=("mitdb", "vfdb"),
        description="Detects verified (VT rhythm segments vs non-VT ECG windows.",
    ),
    "ventricular_fibrillation": Stage2ClassifierSpec(
        target_name="ventricular_fibrillation",
        display_name=STAGE2_DISPLAY_NAMES["ventricular_fibrillation"],
        positive_sources=("mitdb", "vfdb"),
        description="Detects verified (VF / (VFIB / (VFL segments vs non-VF ECG windows.",
    ),
    "bradycardia_tachycardia": Stage2ClassifierSpec(
        target_name="bradycardia_tachycardia",
        display_name=STAGE2_DISPLAY_NAMES["bradycardia_tachycardia"],
        positive_sources=("mitdb", "vfdb", "nsrdb"),
        description=(
            "Detects rate extremes (<50 bpm bradycardia or >110 bpm tachycardia) or "
            "explicit (B/(SBR/(T rhythm annotations on acceptable-SQI windows."
        ),
    ),
}


def train_stage2_head(
    target_name: str,
    data_root: Path = DATA_DIR,
    stage2_dir: Path = STAGE2_MODEL_DIR,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    max_windows_per_record: Optional[int] = 180,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train a modular binary Stage 2 head using patient-wise splits."""
    if target_name not in STAGE2_REGISTRY:
        raise ValueError(f"Unknown Stage 2 target '{target_name}'. Supported: {STAGE2_TARGETS}")

    spec = STAGE2_REGISTRY[target_name]
    X_rows: List[np.ndarray] = []
    y_bin: List[str] = []
    subject_ids: List[str] = []
    dataset_ids: List[str] = []
    record_names: List[str] = []

    for ds_id in DATASET_REGISTRY:
        ds_dir = get_dataset_dir(ds_id, data_root)
        for rec_name in discover_records(ds_dir):
            try:
                rec = load_wfdb_record(ds_id, rec_name, data_root=data_root)
                windows = extract_labeled_windows(rec, config=config, max_windows_per_record=max_windows_per_record)
            except Exception:
                continue

            for win in windows:
                if not win.sqi_acceptable:
                    continue
                feats = extract_window_features(win.normalized_signal, fs=float(config.target_fs))
                is_pos = win.stage2_label == target_name
                if target_name == "bradycardia_tachycardia" and not is_pos:
                    hr = feats["hr_bpm"]
                    if win.stage1_label == "normal_rhythm" and ((0 < hr < 50.0) or hr > 110.0):
                        is_pos = True

                X_rows.append(features_dict_to_vector(feats))
                y_bin.append(target_name if is_pos else "negative")
                subject_ids.append(win.subject_id)
                dataset_ids.append(win.dataset_id)
                record_names.append(win.record_name)

    pos_count = sum(1 for lbl in y_bin if lbl == target_name)
    if pos_count < spec.min_positive_windows:
        return {
            "target_name": target_name,
            "status": "insufficient_verified_positive_samples",
            "positive_windows_found": pos_count,
            "required_minimum": spec.min_positive_windows,
            "note": (
                f"Only {pos_count} verified positive windows for '{target_name}' found locally. "
                "Download additional PhysioNet records containing this rhythm annotation before training."
            ),
        }

    # Reuse existing patient-wise split manifest when subjects match, or build a patient-wise split
    subject_to_split: Dict[str, str] = {}
    if SPLIT_MANIFEST_PATH.exists():
        manifest = json.loads(SPLIT_MANIFEST_PATH.read_text(encoding="utf-8"))
        existing = manifest.get("subject_to_split", {})
        if all(s in existing for s in subject_ids):
            subject_to_split = existing

    if not subject_to_split:
        manifest = create_patient_wise_splits(
            subject_ids=subject_ids,
            labels=y_bin,
            dataset_ids=dataset_ids,
            record_names=record_names,
            seed=seed,
            output_path=None,
        )
        subject_to_split = manifest["subject_to_split"]

    X = np.vstack(X_rows)
    y_arr = np.asarray(y_bin)
    split_arr = np.asarray([subject_to_split[s] for s in subject_ids])
    train_mask = split_arr != "test"
    test_mask = split_arr == "test"

    if not np.any(test_mask) or len(set(y_arr[train_mask])) < 2:
        return {
            "target_name": target_name,
            "status": "insufficient_split_class_diversity",
            "positive_windows_found": pos_count,
        }

    pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler()),
        (
            "clf",
            ExtraTreesClassifier(
                n_estimators=220,
                min_samples_leaf=2,
                class_weight="balanced_subsample",
                random_state=seed,
                n_jobs=-1,
            ),
        ),
    ])
    pipe.fit(X[train_mask], y_arr[train_mask])
    y_test_pred = pipe.predict(X[test_mask])

    report = compute_classification_report(
        y_true=y_arr[test_mask].tolist(),
        y_pred=y_test_pred.tolist(),
        class_names=["negative", target_name],
        split_name="held_out_test",
    )

    head_dir = stage2_dir / target_name
    head_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "target_name": target_name,
        "display_name": spec.display_name,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "classes": list(pipe.classes_),
        "feature_names": list(FEATURE_NAMES),
        "preprocessing": config.to_dict(),
        "estimator": pipe,
    }
    joblib.dump(bundle, head_dir / "model.joblib", compress=3)
    result = {
        "target_name": target_name,
        "status": "trained",
        "spec": asdict(spec),
        "positive_windows_found": pos_count,
        "test_evaluation": report,
    }
    (head_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def load_stage2_heads(stage2_dir: Path = STAGE2_MODEL_DIR) -> Dict[str, Dict[str, Any]]:
    """Load all trained Stage 2 heads available on disk."""
    heads: Dict[str, Dict[str, Any]] = {}
    if not stage2_dir.exists():
        return heads
    for target in STAGE2_TARGETS:
        model_path = stage2_dir / target / "model.joblib"
        if model_path.exists():
            heads[target] = joblib.load(model_path)
    return heads


def get_stage2_registry_status(stage2_dir: Path = STAGE2_MODEL_DIR) -> List[Dict[str, Any]]:
    """Return status of every registered Stage 2 target (trained vs ready/pending)."""
    items: List[Dict[str, Any]] = []
    for target, spec in STAGE2_REGISTRY.items():
        metrics_path = stage2_dir / target / "metrics.json"
        model_path = stage2_dir / target / "model.joblib"
        metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None
        items.append({
            "target_name": target,
            "display_name": spec.display_name,
            "positive_sources": list(spec.positive_sources),
            "description": spec.description,
            "is_trained": model_path.exists(),
            "metrics": metrics,
        })
    return items
