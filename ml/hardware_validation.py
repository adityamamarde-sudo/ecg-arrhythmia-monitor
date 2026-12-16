"""Validation harness for real ESP32 + AD8232 hardware ECG recordings.

Reads captured hardware recordings from ``data/ad8232_recordings/`` (CSV, JSON,
or WFDB), accounts for AD8232 ADC-to-mV scaling, sampling frequency resampling,
lead polarity/configuration, and signal quality checks, then evaluates the saved
Stage 1 model without fabricating hardware results.
"""

from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import wfdb

from ml.config import (
    AD8232_DATA_DIR,
    DEFAULT_PREPROCESSING,
    HARDWARE_VALIDATION_PATH,
    PreprocessingConfig,
    STAGE1_CLASSES,
    STAGE1_MODEL_DIR,
    UNCERTAIN_LABEL,
)
from ml.evaluate import compute_classification_report
from ml.features import extract_window_features, features_dict_to_vector
from ml.preprocessing import ad8232_adc_to_mv, preprocess_window


def load_ad8232_recording(file_path: Path) -> Dict[str, Any]:
    """Load an AD8232 hardware capture from CSV, JSON, or WFDB (.hea/.dat).

    CSV convention: optional metadata comment lines starting with ``#`` (e.g.
    ``# fs=250``, ``# units=adc_12bit``, ``# label=normal_rhythm``, ``# lead=Lead_I``),
    followed by header/columns such as ``sample`` / ``adc`` / ``mv`` and optional ``lead_off``.
    JSON convention: ``{"fs": 250, "units": "adc_12bit"|"mv", "samples": [...], "lead_off": [...], "label": ...}``.
    """
    suffix = file_path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(file_path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError("JSON ECG file must contain a JSON object with 'samples' or 'samples_mv'.")
        if "samples" in payload:
            raw_samples = payload["samples"]
            units = str(payload.get("units", "adc_12bit"))
        elif "samples_mv" in payload:
            # Exported Patient Record sessions already store calibrated millivolt values.
            raw_samples = payload["samples_mv"]
            units = "mv"
        else:
            raise ValueError(
                "JSON ECG file is missing 'samples' (AD8232 capture) or 'samples_mv' (Patient Record export)."
            )

        samples = np.asarray(raw_samples, dtype=np.float64)
        if samples.ndim != 1 or samples.size == 0:
            raise ValueError("JSON ECG file contains no 1D samples to analyze.")

        fs = float(payload.get("fs", payload.get("sampling_frequency", 250.0)))
        lead_config = str(
            payload.get("lead_config", payload.get("lead_configuration", "AD8232 Single-Lead (RA/LA/LL)"))
        )
        lead_off_raw = payload.get("lead_off")
        if lead_off_raw is None:
            lead_off_flags = np.zeros(samples.size, dtype=bool)
        else:
            lead_off_flags = np.asarray(lead_off_raw, dtype=bool)
            if lead_off_flags.size != samples.size:
                lead_off_flags = np.zeros(samples.size, dtype=bool)

        raw_adc = samples.copy() if "adc" in units.lower() else None
        signal_mv = ad8232_adc_to_mv(samples) if "adc" in units.lower() else samples
        return {
            "file": file_path.name,
            "fs": fs,
            "units": units,
            "lead_config": lead_config,
            "invert_polarity": bool(payload.get("invert_polarity", False)),
            "ground_truth_label": payload.get("label") or payload.get("dominant_class"),
            "signal_mv": signal_mv,
            "raw_adc": raw_adc,
            "lead_off": lead_off_flags,
        }

    if suffix == ".csv":
        meta: Dict[str, str] = {}
        rows: List[Dict[str, str]] = []
        data_lines: List[str] = []
        for line in file_path.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if not stripped:
                continue
            if stripped.startswith("#"):
                kv = stripped[1:].strip()
                if "=" in kv:
                    k, v = kv.split("=", 1)
                    meta[k.strip().lower()] = v.strip()
            else:
                data_lines.append(stripped)

        if not data_lines:
            raise ValueError(f"Empty CSV file: {file_path}")

        reader = csv.DictReader(data_lines)
        if reader.fieldnames and any(k.lower() in ("adc", "mv", "sample", "value", "ecg") for k in reader.fieldnames):
            for r in reader:
                rows.append({k.strip().lower(): v.strip() for k, v in r.items() if k is not None})
            col = next(c for c in ("mv", "adc", "ecg", "sample", "value") if c in rows[0])
            vals = np.asarray([float(r[col]) for r in rows], dtype=np.float64)
            lo_col = "lead_off" if "lead_off" in rows[0] else None
            lead_off_flags = np.asarray([bool(int(float(r[lo_col]))) for r in rows], dtype=bool) if lo_col else np.zeros(vals.size, dtype=bool)
            units = meta.get("units", "adc_12bit" if col == "adc" else "mv")
        else:
            vals = np.asarray([float(line.split(",")[0]) for line in data_lines], dtype=np.float64)
            lead_off_flags = np.zeros(vals.size, dtype=bool)
            units = meta.get("units", "adc_12bit")

        fs = float(meta.get("fs", 250.0))
        raw_adc = vals.copy() if "adc" in units.lower() else None
        signal_mv = ad8232_adc_to_mv(vals) if "adc" in units.lower() else vals
        return {
            "file": file_path.name,
            "fs": fs,
            "units": units,
            "lead_config": meta.get("lead", "AD8232 Single-Lead (RA/LA/LL)"),
            "invert_polarity": meta.get("invert_polarity", "false").lower() == "true",
            "ground_truth_label": meta.get("label"),
            "signal_mv": signal_mv,
            "raw_adc": raw_adc,
            "lead_off": lead_off_flags,
        }

    if suffix == ".hea":
        rec = wfdb.rdrecord(str(file_path.with_suffix("")), channels=[0])
        sig = np.nan_to_num(np.asarray(rec.p_signal[:, 0], dtype=np.float64), nan=0.0)
        return {
            "file": file_path.name,
            "fs": float(rec.fs),
            "units": (rec.units[0] if rec.units else "mV"),
            "lead_config": f"WFDB Single-Lead ({rec.sig_name[0] if rec.sig_name else 'CH0'})",
            "invert_polarity": False,
            "ground_truth_label": None,
            "signal_mv": sig,
            "raw_adc": None,
            "lead_off": np.zeros(sig.size, dtype=bool),
        }

    raise ValueError(f"Unsupported AD8232 recording format: {file_path}")


def classify_window_with_uncertainty(
    bundle: Dict[str, Any],
    normalized_window: np.ndarray,
    sqi_acceptable: bool,
    sqi_score: float,
    sqi_reasons: List[str],
    config: PreprocessingConfig,
) -> Dict[str, Any]:
    """Run Stage 1 model inference with SQI, motion-artifact, and rhythm-certainty gating."""
    if not sqi_acceptable:
        return {
            "predicted_class": "noisy_signal",
            "raw_top_class": "noisy_signal",
            "confidence": round(max(0.0, 1.0 - sqi_score), 4),
            "is_uncertain": False,
            "motion_artifact_detected": True,
            "reason": (
                "Motion / signal artifact detected ("
                + ("; ".join(sqi_reasons) if sqi_reasons else f"SQI {sqi_score:.2f} below threshold")
                + ")"
            ),
            "probabilities": {},
        }

    feats = extract_window_features(normalized_window, fs=float(config.target_fs))
    X = features_dict_to_vector(feats).reshape(1, -1)
    est = bundle["estimator"]
    classes = list(bundle["classes"])
    probs = est.predict_proba(X)[0]
    prob_map = {cls: float(p) for cls, p in zip(classes, probs)}
    order = np.argsort(probs)[::-1]
    top_idx = int(order[0])
    top_class = classes[top_idx]
    top_prob = float(probs[top_idx])
    second_prob = float(probs[int(order[1])]) if len(order) > 1 else 0.0
    margin = top_prob - second_prob

    p_clip = np.clip(probs, 1e-12, 1.0)
    norm_entropy = float(-np.sum(p_clip * np.log(p_clip)) / max(np.log(len(classes)), 1.0))

    p_noisy = prob_map.get("noisy_signal", 0.0)
    p_normal = prob_map.get("normal_rhythm", 0.0)
    max_arrhythmia_prob = max(
        (p for c, p in prob_map.items() if c not in ("normal_rhythm", "noisy_signal")),
        default=0.0,
    )
    clean_mass = max(1.0 - p_noisy, 1e-6)
    normal_cond = p_normal / clean_mass
    normal_margin_vs_arr = p_normal - max_arrhythmia_prob

    uncertain = (
        top_prob < config.confidence_threshold
        or margin < config.confidence_margin_threshold
        or norm_entropy > config.max_normalized_entropy
    )

    predicted_class = UNCERTAIN_LABEL if uncertain else top_class
    motion_artifact_detected = False
    reason = "Confident supported Stage 1 pattern"

    if not uncertain:
        if top_class == "noisy_signal":
            motion_artifact_detected = True
            reason = f"Motion / signal artifact detected (p={top_prob:.2f})"
    else:
        # 1) Normal sinus rhythm masked only by mild motion/contact artifact probability
        if (
            top_class == "normal_rhythm"
            and p_noisy >= 0.15
            and p_normal >= 0.38
            and normal_cond >= 0.60
            and normal_margin_vs_arr >= 0.20
        ):
            predicted_class = "normal_rhythm"
            uncertain = False
            motion_artifact_detected = True
            reason = (
                f"Pattern consistent with normal sinus rhythm with motion/baseline artifact "
                f"(normal p={p_normal:.2f}, artifact p={p_noisy:.2f}, rhythm share={normal_cond:.0%})"
            )
        # 2) Motion/noise-dominated window where no arrhythmia dominates
        elif top_class == "noisy_signal" or (
            p_noisy >= 0.24 and top_prob < 0.38 and max_arrhythmia_prob < 0.25
        ):
            predicted_class = "noisy_signal"
            uncertain = False
            motion_artifact_detected = True
            reason = (
                f"Motion / electrode artifact detected (artifact p={p_noisy:.2f}, top p={top_prob:.2f})"
            )
        else:
            reason = (
                f"Low certainty (p={top_prob:.2f}, margin={margin:.2f}, entropy={norm_entropy:.2f}) — "
                "routed to clinical review"
            )

    return {
        "predicted_class": predicted_class,
        "raw_top_class": top_class,
        "confidence": round(top_prob, 4),
        "margin": round(margin, 4),
        "normalized_entropy": round(norm_entropy, 4),
        "is_uncertain": uncertain,
        "motion_artifact_detected": motion_artifact_detected,
        "reason": reason,
        "hr_bpm": round(feats["hr_bpm"], 1),
        "probabilities": {cls: round(float(p), 4) for cls, p in zip(classes, probs)},
    }


def validate_ad8232_recordings(
    recordings_dir: Path = AD8232_DATA_DIR,
    model_dir: Path = STAGE1_MODEL_DIR,
    output_path: Optional[Path] = HARDWARE_VALIDATION_PATH,
) -> Dict[str, Any]:
    """Validate the saved Stage 1 model on actual AD8232 hardware captures."""
    recordings_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(
        [
            p
            for p in recordings_dir.iterdir()
            if p.is_file() and p.suffix.lower() in (".csv", ".json", ".hea")
        ]
    )

    model_path = model_dir / "model.joblib"
    if not model_path.exists():
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "model_not_trained",
            "recordings_dir": str(recordings_dir),
            "recording_count": len(files),
            "message": "Train Stage 1 model first before running AD8232 hardware validation.",
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    if not files:
        report = {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "status": "awaiting_hardware_recordings",
            "recordings_dir": str(recordings_dir),
            "recording_count": 0,
            "message": (
                "No actual AD8232 hardware recordings found in data/ad8232_recordings/. "
                "Capture recordings from the ESP32 + AD8232 (CSV/JSON/WFDB) and re-run validation."
            ),
        }
        if output_path is not None:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        return report

    bundle = joblib.load(model_path)
    cfg_dict = bundle.get("preprocessing", {})
    valid_fields = {k: v for k, v in cfg_dict.items() if k in PreprocessingConfig.__dataclass_fields__}
    config = PreprocessingConfig(**valid_fields)

    per_recording: List[Dict[str, Any]] = []
    y_true_labeled: List[str] = []
    y_pred_labeled: List[str] = []
    overall_preds: Counter[str] = Counter()

    for fpath in files:
        rec = load_ad8232_recording(fpath)
        fs = float(rec["fs"])
        sig = rec["signal_mv"]
        raw_adc = rec["raw_adc"]
        lead_off = rec["lead_off"]
        win_len = int(round(fs * config.window_seconds))
        step_len = int(round(fs * config.step_seconds))

        win_preds: Counter[str] = Counter()
        sqi_scores: List[float] = []
        hr_vals: List[float] = []
        uncertain_count = 0
        total_windows = 0

        for start in range(0, max(0, sig.size - win_len + 1), max(1, step_len)):
            end = start + win_len
            seg = sig[start:end]
            seg_adc = raw_adc[start:end] if raw_adc is not None else None
            seg_lo = bool(np.any(lead_off[start:end]))
            _, norm, sqi = preprocess_window(
                seg,
                orig_fs=fs,
                config=config,
                lead_off=seg_lo,
                raw_adc_values=seg_adc,
                invert_polarity=bool(rec["invert_polarity"]),
            )
            res = classify_window_with_uncertainty(
                bundle=bundle,
                normalized_window=norm,
                sqi_acceptable=sqi.is_acceptable,
                sqi_score=sqi.score,
                sqi_reasons=sqi.reasons,
                config=config,
            )
            total_windows += 1
            sqi_scores.append(sqi.score)
            pred = res["predicted_class"]
            win_preds[pred] += 1
            overall_preds[pred] += 1
            if res["is_uncertain"]:
                uncertain_count += 1
            if res.get("hr_bpm", 0.0) > 0:
                hr_vals.append(float(res["hr_bpm"]))

            gt = rec.get("ground_truth_label")
            if gt in STAGE1_CLASSES:
                y_true_labeled.append(gt)
                y_pred_labeled.append(res["raw_top_class"] or "noisy_signal")

        per_recording.append({
            "file": rec["file"],
            "orig_fs_hz": fs,
            "units": rec["units"],
            "lead_config": rec["lead_config"],
            "total_windows": total_windows,
            "mean_sqi": round(float(np.mean(sqi_scores)), 4) if sqi_scores else 0.0,
            "mean_hr_bpm": round(float(np.mean(hr_vals)), 1) if hr_vals else 0.0,
            "uncertain_windows": uncertain_count,
            "prediction_counts": dict(win_preds),
            "ground_truth_label": rec.get("ground_truth_label"),
        })

    labeled_eval = (
        compute_classification_report(
            y_true=y_true_labeled,
            y_pred=y_pred_labeled,
            class_names=STAGE1_CLASSES,
            split_name="ad8232_hardware_labeled",
        )
        if y_true_labeled
        else None
    )

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "validated",
        "model_version": bundle.get("model_version", "stage1_v1"),
        "recordings_dir": str(recordings_dir),
        "recording_count": len(per_recording),
        "overall_prediction_counts": dict(overall_preds),
        "per_recording": per_recording,
        "labeled_hardware_evaluation": labeled_eval,
        "notes": [
            "Accounts for AD8232 12-bit ADC to mV scaling, resampling to 250 Hz, 0.5-40 Hz bandpass, 50/60 Hz notch, and robust z-score parity.",
            "Hardware validation reflects only actual recordings placed in data/ad8232_recordings/.",
        ],
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    out = validate_ad8232_recordings()
    print(f"AD8232 validation status: {out['status']} ({out.get('recording_count', 0)} recordings)")
