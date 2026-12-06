"""Offline Stage 1 training pipeline with patient-wise splits and class-imbalance handling.

Stage 1 classes:
- normal_rhythm
- atrial_fibrillation
- pvc
- sv_ectopic
- other_abnormal
- noisy_signal

Strictly tunes candidate models/weights on train/val only and evaluates once on the
held-out patient-wise test set. Saves model artifact, preprocessing config,
split manifest, and evaluation metrics.
"""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler
from sklearn.utils.class_weight import compute_sample_weight

from ml.config import (
    AUDIT_PATH,
    DATA_DIR,
    DEFAULT_PREPROCESSING,
    PreprocessingConfig,
    SPLIT_MANIFEST_PATH,
    STAGE1_CLASSES,
    STAGE1_MODEL_DIR,
)
from ml.dataset_audit import run_dataset_audit
from ml.datasets import DATASET_REGISTRY, get_dataset_dir
from ml.evaluate import compute_classification_report
from ml.features import FEATURE_NAMES, extract_window_features, features_dict_to_vector
from ml.splits import assert_no_patient_leakage, create_patient_wise_splits
from ml.wfdb_loader import discover_records, extract_labeled_windows, load_wfdb_record


def collect_dataset_windows(
    data_root: Path = DATA_DIR,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    max_windows_per_record: Optional[int] = 180,
    max_records_per_dataset: Optional[int] = None,
) -> Tuple[np.ndarray, List[str], List[str], List[str], List[str], List[Optional[str]], Dict[str, Any]]:
    """Load verified records across available PhysioNet datasets and extract features."""
    X_rows: List[np.ndarray] = []
    y_stage1: List[str] = []
    y_stage2: List[Optional[str]] = []
    subject_ids: List[str] = []
    dataset_ids: List[str] = []
    record_names: List[str] = []
    provenance_counts: Counter[str] = Counter()
    dataset_window_counts: Counter[str] = Counter()
    skipped_records: List[str] = []

    for ds_id in DATASET_REGISTRY:
        ds_dir = get_dataset_dir(ds_id, data_root)
        records = discover_records(ds_dir)
        if not records:
            continue
        if max_records_per_dataset is not None:
            records = records[:max_records_per_dataset]

        for rec_name in records:
            try:
                rec = load_wfdb_record(ds_id, rec_name, data_root=data_root)
                windows = extract_labeled_windows(
                    rec,
                    config=config,
                    max_windows_per_record=max_windows_per_record,
                )
            except Exception as exc:
                skipped_records.append(f"{ds_id}/{rec_name}: {exc}")
                continue

            for win in windows:
                feats = extract_window_features(win.normalized_signal, fs=float(config.target_fs))
                X_rows.append(features_dict_to_vector(feats))
                y_stage1.append(win.stage1_label)
                y_stage2.append(win.stage2_label)
                subject_ids.append(win.subject_id)
                dataset_ids.append(win.dataset_id)
                record_names.append(win.record_name)
                provenance_counts[win.provenance] += 1
                dataset_window_counts[win.dataset_id] += 1

    if not X_rows:
        return (
            np.empty((0, len(FEATURE_NAMES)), dtype=np.float64),
            [],
            [],
            [],
            [],
            [],
            {"dataset_window_counts": {}, "provenance_counts": {}, "skipped_records": skipped_records},
        )

    X = np.vstack(X_rows)
    collection_meta = {
        "dataset_window_counts": dict(dataset_window_counts),
        "provenance_counts": dict(provenance_counts),
        "skipped_records": skipped_records,
    }
    return X, y_stage1, subject_ids, dataset_ids, record_names, y_stage2, collection_meta


def _build_candidate_models(seed: int = 42) -> Dict[str, Any]:
    """Create candidate CPU-friendly classifiers supporting class imbalance weighting."""
    return {
        "extra_trees_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "clf",
                ExtraTreesClassifier(
                    n_estimators=280,
                    max_depth=14,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]),
        "random_forest_balanced": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "clf",
                RandomForestClassifier(
                    n_estimators=260,
                    max_depth=14,
                    min_samples_leaf=4,
                    class_weight="balanced_subsample",
                    random_state=seed,
                    n_jobs=-1,
                ),
            ),
        ]),
        "hist_gb": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
            (
                "clf",
                HistGradientBoostingClassifier(
                    max_iter=220,
                    max_depth=6,
                    min_samples_leaf=15,
                    learning_rate=0.05,
                    l2_regularization=1.0,
                    random_state=seed,
                ),
            ),
        ]),
    }


def _fit_with_sample_weights(model: Pipeline, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray) -> Pipeline:
    model.fit(X, y, clf__sample_weight=sample_weight)
    return model


def train_stage1_pipeline(
    data_root: Path = DATA_DIR,
    model_dir: Path = STAGE1_MODEL_DIR,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    max_windows_per_record: Optional[int] = 180,
    max_records_per_dataset: Optional[int] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run full offline audit, patient-wise split, imbalance-weighted training, calibration, and test eval."""
    audit_report = run_dataset_audit(data_root=data_root, output_path=AUDIT_PATH)
    X, y_list, subject_ids, dataset_ids, record_names, _, collection_meta = collect_dataset_windows(
        data_root=data_root,
        config=config,
        max_windows_per_record=max_windows_per_record,
        max_records_per_dataset=max_records_per_dataset,
    )

    if X.shape[0] == 0:
        raise RuntimeError(
            f"No verified WFDB windows found under {data_root}. "
            "Download PhysioNet datasets first via `python -m ml.download_datasets`."
        )

    manifest = create_patient_wise_splits(
        subject_ids=subject_ids,
        labels=y_list,
        dataset_ids=dataset_ids,
        record_names=record_names,
        seed=seed,
        output_path=SPLIT_MANIFEST_PATH,
    )
    subject_to_split = manifest["subject_to_split"]
    assert_no_patient_leakage(subject_to_split)

    split_arr = np.asarray([subject_to_split[s] for s in subject_ids])
    y_arr = np.asarray(y_list)
    ds_arr = np.asarray(dataset_ids)

    train_idx = split_arr == "train"
    val_idx = split_arr == "val"
    test_idx = split_arr == "test"

    X_train, y_train = X[train_idx], y_arr[train_idx]
    X_val, y_val = X[val_idx], y_arr[val_idx]
    X_test, y_test = X[test_idx], y_arr[test_idx]
    ds_test = ds_arr[test_idx].tolist()

    # Smoothed inverse-frequency sample weights to address class imbalance without extreme variance
    raw_weights = compute_sample_weight("balanced", y_train)
    capped_weights = np.clip(raw_weights, 0.25, 12.0)

    candidates = _build_candidate_models(seed=seed)
    val_scores: Dict[str, float] = {}
    fitted_candidates: Dict[str, Pipeline] = {}

    for name, pipe in candidates.items():
        if name == "hist_gb":
            _fit_with_sample_weights(pipe, X_train, y_train, capped_weights)
        else:
            # Tree ensembles already use class_weight='balanced_subsample'; avoid double-weighting
            pipe.fit(X_train, y_train)
        val_pred = pipe.predict(X_val)
        present_val = sorted(set(y_val.tolist()))
        score = float(f1_score(y_val, val_pred, labels=present_val, average="macro", zero_division=0))
        val_scores[name] = round(score, 4)
        fitted_candidates[name] = pipe

    best_name = max(val_scores, key=lambda k: val_scores[k])
    best_model = fitted_candidates[best_name]
    best_val_score = val_scores[best_name]

    # Only retain probability calibration if it strictly improves validation macro-F1
    # (prevents majority-class prior shift from suppressing minority arrhythmia classes).
    calibration_applied = False
    final_estimator: Any = best_model
    train_classes = set(y_train.tolist())
    val_counts = Counter(y_val.tolist())
    if train_classes.issubset(set(val_counts.keys())) and min(val_counts.values()) >= 5:
        try:
            from sklearn.frozen import FrozenEstimator
            calibrated = CalibratedClassifierCV(FrozenEstimator(best_model), method="sigmoid")
            calibrated.fit(X_val, y_val)
            cal_pred = calibrated.predict(X_val)
            present_val = sorted(set(y_val.tolist()))
            cal_score = float(f1_score(y_val, cal_pred, labels=present_val, average="macro", zero_division=0))
            if cal_score > best_val_score + 0.01:
                final_estimator = calibrated
                calibration_applied = True
        except Exception:
            final_estimator = best_model
            calibration_applied = False

    # Single held-out test evaluation (never used for selection)
    y_test_pred = final_estimator.predict(X_test)
    test_report = compute_classification_report(
        y_true=y_test.tolist(),
        y_pred=y_test_pred.tolist(),
        class_names=STAGE1_CLASSES,
        dataset_ids=ds_test,
        split_name="held_out_test",
    )

    model_classes = list(final_estimator.classes_)
    trained_at = datetime.now(timezone.utc).isoformat()
    model_version = "stage1_v1"

    model_dir.mkdir(parents=True, exist_ok=True)
    bundle = {
        "model_version": model_version,
        "trained_at_utc": trained_at,
        "estimator_name": best_name,
        "calibration_applied": calibration_applied,
        "classes": model_classes,
        "feature_names": list(FEATURE_NAMES),
        "preprocessing": config.to_dict(),
        "estimator": final_estimator,
    }
    joblib.dump(bundle, model_dir / "model.joblib")

    (model_dir / "preprocessing_config.json").write_text(
        json.dumps(config.to_dict(), indent=2),
        encoding="utf-8",
    )

    metrics_payload = {
        "model_version": model_version,
        "trained_at_utc": trained_at,
        "estimator_name": best_name,
        "calibration_applied": calibration_applied,
        "validation_macro_f1_by_candidate": val_scores,
        "classes_trained": model_classes,
        "missing_stage1_classes_in_training": [c for c in STAGE1_CLASSES if c not in model_classes],
        "split_summary": {
            sp: {
                "subject_count": manifest["splits"][sp]["subject_count"],
                "window_count": manifest["splits"][sp]["window_count"],
                "class_distribution": manifest["splits"][sp]["class_distribution"],
            }
            for sp in ("train", "val", "test")
        },
        "collection_metadata": collection_meta,
        "test_evaluation": test_report,
        "limitations": [
            "Research/educational single-lead ECG screening prototype; NOT clinically validated.",
            "Performance depends on verified local PhysioNet records and may degrade under AD8232 motion noise or inverted electrode placement.",
            "Uncertain, low-SQI, or out-of-distribution windows are routed to 'Unclassified – clinical review required'.",
        ],
    }
    (model_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")

    model_card = {
        "model_version": model_version,
        "stage": "Stage 1",
        "intended_use": "Educational/research single-lead ECG arrhythmia screening prototype.",
        "not_for": "Clinical diagnosis, emergency triage, or pacemaker/defibrillator control.",
        "trained_at_utc": trained_at,
        "datasets_audited": {
            ds_id: {
                "status": info["status"],
                "record_count": info["record_count"],
                "verified_stage1_classes": info["verified_stage1_classes"],
            }
            for ds_id, info in audit_report["datasets"].items()
        },
        "classes_trained": model_classes,
        "preprocessing": config.to_dict(),
    }
    (model_dir / "model_card.json").write_text(json.dumps(model_card, indent=2), encoding="utf-8")

    return metrics_payload


if __name__ == "__main__":
    result = train_stage1_pipeline()
    print(
        f"Stage 1 trained ({result['estimator_name']}, calibrated={result['calibration_applied']}). "
        f"Test macro-F1 (present classes): {result['test_evaluation']['macro_f1_present_classes']}"
    )
