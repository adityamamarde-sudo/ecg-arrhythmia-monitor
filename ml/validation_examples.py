"""Independent held-out test validation and proof-of-classification generator.

Reads ONLY recordings in the untouched ``test`` partition of ``split_manifest.json``
(never used during training or model selection), computes per-class metrics +
ROC-AUC (where valid), and captures real concrete test examples (correct normal,
correct abnormal, incorrect, and uncertain) complete with waveform, PQRST
measurements, and exact model explainability.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np
from sklearn.metrics import roc_auc_score

from backend.clinical_guidance import build_educational_guidance
from ml.config import (
    ARTIFACTS_DIR,
    DATA_DIR,
    DEFAULT_PREPROCESSING,
    PreprocessingConfig,
    SPLIT_MANIFEST_PATH,
    STAGE1_CLASSES,
    STAGE1_DISPLAY_NAMES,
    STAGE1_MODEL_DIR,
    UNCERTAIN_LABEL,
)
from ml.evaluate import compute_classification_report
from ml.explainability import explain_stage1_prediction
from ml.features import extract_window_features, features_dict_to_vector
from ml.measurements import extract_ecg_measurements
from ml.preprocessing import preprocess_window
from ml.wfdb_loader import discover_records, label_window_from_record, load_wfdb_record
from ml.datasets import DATASET_REGISTRY, get_dataset_dir

VALIDATION_PROOF_PATH = ARTIFACTS_DIR / "validation_proof.json"


def _compute_ovr_roc_auc(
    y_true: List[str],
    prob_rows: np.ndarray,
    classes: List[str],
) -> Dict[str, Optional[float]]:
    """Compute honest one-vs-rest ROC-AUC per class only when both positive and negative exist."""
    y_arr = np.asarray(y_true)
    aucs: Dict[str, Optional[float]] = {}
    for idx, cls in enumerate(classes):
        y_bin = (y_arr == cls).astype(int)
        if np.sum(y_bin == 1) >= 2 and np.sum(y_bin == 0) >= 2:
            aucs[cls] = round(float(roc_auc_score(y_bin, prob_rows[:, idx])), 4)
        else:
            aucs[cls] = None
    return aucs


def generate_validation_proof(
    data_root: Path = DATA_DIR,
    model_dir: Path = STAGE1_MODEL_DIR,
    split_manifest_path: Path = SPLIT_MANIFEST_PATH,
    output_path: Path = VALIDATION_PROOF_PATH,
    max_windows_per_record: Optional[int] = 720,
) -> Dict[str, Any]:
    """Evaluate Stage 1 strictly on untouched held-out test records and build proof examples."""
    model_path = model_dir / "model.joblib"
    if not model_path.exists() or not split_manifest_path.exists():
        raise RuntimeError("Trained Stage 1 model and split_manifest.json are required first.")

    bundle = joblib.load(model_path)
    est = bundle["estimator"]
    if hasattr(est, "named_steps"):
        for step in est.named_steps.values():
            if hasattr(step, "n_jobs"):
                step.n_jobs = 1

    cfg_dict = bundle.get("preprocessing", {})
    valid_fields = {k: v for k, v in cfg_dict.items() if k in PreprocessingConfig.__dataclass_fields__}
    config = PreprocessingConfig(**valid_fields)

    manifest = json.loads(split_manifest_path.read_text(encoding="utf-8"))
    subject_to_split = manifest.get("subject_to_split", {})
    test_records = set(manifest.get("splits", {}).get("test", {}).get("records", []))

    classes = list(bundle["classes"])
    y_true_all: List[str] = []
    y_pred_all: List[str] = []
    ds_all: List[str] = []
    prob_rows: List[np.ndarray] = []

    candidates: Dict[str, List[Dict[str, Any]]] = {
        "correct_normal": [],
        "correct_abnormal": [],
        "incorrect": [],
        "uncertain": [],
    }

    for ds_id in DATASET_REGISTRY:
        ds_dir = get_dataset_dir(ds_id, data_root)
        for rec_name in discover_records(ds_dir):
            if f"{ds_id}/{rec_name}" not in test_records:
                continue
            rec = load_wfdb_record(ds_id, rec_name, data_root=data_root)
            if subject_to_split.get(rec.subject_id) != "test":
                continue

            win_orig = int(round(rec.fs * config.window_seconds))
            step_orig = int(round(rec.fs * config.step_seconds))
            if win_orig <= 0 or step_orig <= 0 or rec.signal.size < win_orig:
                continue

            win_count = 0
            for start in range(0, rec.signal.size - win_orig + 1, step_orig):
                if max_windows_per_record is not None and win_count >= max_windows_per_record:
                    break
                end = start + win_orig
                gt_label, _, _ = label_window_from_record(rec, start, end)
                if gt_label is None:
                    continue

                seg = rec.signal[start:end]
                filtered, norm, sqi = preprocess_window(seg, orig_fs=rec.fs, config=config)
                if not sqi.is_acceptable and gt_label != "noisy_signal":
                    continue

                win_count += 1
                feats = extract_window_features(norm, fs=float(config.target_fs))
                X_vec = features_dict_to_vector(feats).reshape(1, -1)
                probs = est.predict_proba(X_vec)[0]
                order = np.argsort(probs)[::-1]
                top_idx = int(order[0])
                raw_top = classes[top_idx]
                top_prob = float(probs[top_idx])
                second_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
                margin = top_prob - second_prob
                p_clip = np.clip(probs, 1e-12, 1.0)
                norm_ent = float(-np.sum(p_clip * np.log(p_clip)) / max(np.log(len(classes)), 1.0))

                uncertain = (
                    (not sqi.is_acceptable)
                    or top_prob < config.confidence_threshold
                    or margin < config.confidence_margin_threshold
                    or norm_ent > config.max_normalized_entropy
                )

                y_true_all.append(gt_label)
                y_pred_all.append(raw_top)
                ds_all.append(ds_id)
                prob_rows.append(probs)

                # Capture representative proof examples across categories (cap per bucket)
                bucket: Optional[str] = None
                if uncertain and len(candidates["uncertain"]) < 4:
                    bucket = "uncertain"
                elif (not uncertain) and raw_top == gt_label and gt_label == "normal_rhythm" and len(candidates["correct_normal"]) < 3:
                    bucket = "correct_normal"
                elif (not uncertain) and raw_top == gt_label and gt_label != "normal_rhythm" and len(candidates["correct_abnormal"]) < 6:
                    # Diversify abnormal classes
                    seen_abn = {ex["ground_truth_label"] for ex in candidates["correct_abnormal"]}
                    if gt_label not in seen_abn or len(candidates["correct_abnormal"]) < 4:
                        bucket = "correct_abnormal"
                elif raw_top != gt_label and len(candidates["incorrect"]) < 4:
                    bucket = "incorrect"

                if bucket is not None:
                    prob_map = {c: round(float(p), 4) for c, p in zip(classes, probs)}
                    final_pred = (
                        "noisy_signal"
                        if not sqi.is_acceptable
                        else (UNCERTAIN_LABEL if uncertain else raw_top)
                    )
                    meas = extract_ecg_measurements(
                        filtered_signal=filtered,
                        fs=float(config.target_fs),
                        sqi=sqi,
                        units=rec.units,
                        window_label=f"5.0 s ({round(start / rec.fs, 1)}–{round(end / rec.fs, 1)} s)",
                    )
                    expl = explain_stage1_prediction(
                        bundle=bundle,
                        feature_dict=feats,
                        probabilities=prob_map,
                        target_class=raw_top,
                    )
                    guidance = build_educational_guidance(
                        predicted_class=final_pred,
                        raw_top_class=raw_top,
                        hr_bpm=meas["by_key"]["hr_avg"]["value"],
                        sqi_acceptable=sqi.is_acceptable,
                    )
                    candidates[bucket].append({
                        "example_id": f"{bucket}_{ds_id}_{rec_name}_{win_count}",
                        "category": bucket,
                        "dataset_id": ds_id,
                        "record_name": rec_name,
                        "subject_id": rec.subject_id,
                        "channel_name": rec.channel_name,
                        "orig_fs_hz": rec.fs,
                        "units": rec.units,
                        "start_sec": round(start / rec.fs, 2),
                        "end_sec": round(end / rec.fs, 2),
                        "ground_truth_label": gt_label,
                        "ground_truth_display": STAGE1_DISPLAY_NAMES.get(gt_label, gt_label),
                        "predicted_label": final_pred,
                        "predicted_display": STAGE1_DISPLAY_NAMES.get(final_pred, final_pred),
                        "raw_top_class": raw_top,
                        "is_correct": (raw_top == gt_label),
                        "is_uncertain": uncertain,
                        "confidence": round(top_prob, 4),
                        "margin": round(margin, 4),
                        "normalized_entropy": round(norm_ent, 4),
                        "sqi": sqi.to_dict(),
                        "probabilities": prob_map,
                        "waveform_filtered_250hz": [round(float(v), 5) for v in filtered.tolist()],
                        "measurements": meas,
                        "explanation": expl,
                        "guidance": guidance,
                    })

    report = compute_classification_report(
        y_true=y_true_all,
        y_pred=y_pred_all,
        class_names=STAGE1_CLASSES,
        dataset_ids=ds_all,
        split_name="held_out_test_untouched",
    )
    prob_mat = np.vstack(prob_rows) if prob_rows else np.empty((0, len(classes)))
    roc_aucs = _compute_ovr_roc_auc(y_true_all, prob_mat, classes) if y_true_all else {}
    valid_aucs = [v for v in roc_aucs.values() if v is not None]
    macro_roc_auc = round(float(np.mean(valid_aucs)), 4) if valid_aucs else None

    examples = (
        candidates["correct_normal"]
        + candidates["correct_abnormal"]
        + candidates["incorrect"]
        + candidates["uncertain"]
    )

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_version": bundle.get("model_version", "stage1_v1"),
        "estimator_name": bundle.get("estimator_name", "unknown"),
        "split_safeguards": {
            "split_strategy": manifest.get("split_strategy"),
            "test_subject_count": manifest.get("splits", {}).get("test", {}).get("subject_count", 0),
            "test_record_count": len(test_records),
            "patient_leakage_checked": True,
            "note": "Evaluated strictly on held-out test subjects never used in training or validation selection.",
        },
        "test_evaluation": report,
        "roc_auc_ovr": roc_aucs,
        "macro_roc_auc": macro_roc_auc,
        "examples_count": len(examples),
        "examples": examples,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = generate_validation_proof()
    print(
        f"Validation proof saved ({res['test_evaluation']['total_samples']} test windows, "
        f"acc={res['test_evaluation']['accuracy']}, macro_roc_auc={res['macro_roc_auc']}, "
        f"examples={res['examples_count']}) -> {VALIDATION_PROOF_PATH}"
    )
