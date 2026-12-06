"""Exact local and global model explainability for the Stage 1 tree-ensemble pipeline.

Computes exact Saabas tree-path feature contributions over the exact 44 features in
``ml.features.FEATURE_NAMES`` ingested by the trained RandomForest / ExtraTrees
pipeline. Never claims unused measurements influenced the model prediction.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.config import STAGE1_DISPLAY_NAMES
from ml.features import FEATURE_NAMES

FEATURE_HUMAN_LABELS: Dict[str, str] = {
    "beat_count": "Detected Beat Count (5s)",
    "hr_bpm": "Heart Rate (bpm)",
    "rr_mean_ms": "Mean RR Interval (ms)",
    "rr_median_ms": "Median RR Interval (ms)",
    "rr_std_ms": "RR Interval Std Dev (ms)",
    "rr_cv": "RR Coefficient of Variation",
    "rmssd_ms": "RR Variability RMSSD (ms)",
    "pnn20": "pNN20 Fraction",
    "pnn50": "pNN50 Fraction",
    "rr_min_ratio": "Min RR / Median RR Ratio",
    "rr_max_ratio": "Max RR / Median RR Ratio",
    "rr_iqr_ms": "RR Interquartile Range (ms)",
    "poincare_sd1_ms": "Poincare SD1 (ms)",
    "poincare_sd2_ms": "Poincare SD2 (ms)",
    "poincare_sd1_sd2_ratio": "Poincare SD1/SD2 Ratio",
    "r_amp_mean": "Mean Normalized R Amplitude",
    "r_amp_std": "R Amplitude Std Dev",
    "r_amp_cv": "R Amplitude Variability (CV)",
    "qrs_width_mean_ms": "Mean QRS Width (ms)",
    "qrs_width_std_ms": "QRS Width Std Dev (ms)",
    "qrs_width_max_ms": "Max QRS Width (ms)",
    "template_corr_mean": "Mean Beat Template Correlation",
    "template_corr_min": "Min Beat Template Correlation",
    "template_rmse_max": "Max Beat Template RMSE",
    "beat_polarity_asymmetry": "Beat Polarity Asymmetry",
    "spec_power_lf_05_4": "Spectral Power 0.5–4 Hz",
    "spec_power_qrs_4_15": "Spectral Power 4–15 Hz",
    "spec_power_hf_15_40": "Spectral Power 15–40 Hz",
    "spec_power_fib_4_9": "Fibrillatory Band Power 4–9 Hz",
    "spec_power_qrs_5_20": "QRS Band Power 5–20 Hz",
    "spec_power_emg_25_40": "EMG Band Power 25–40 Hz",
    "tq_baseline_fib_ratio": "TQ Baseline Activity Ratio",
    "spectral_entropy": "Spectral Entropy",
    "dominant_freq_hz": "Dominant Frequency (Hz)",
    "win_rms": "Window RMS",
    "win_std": "Window Std Dev",
    "win_ptp": "Window Peak-to-Peak",
    "win_skewness": "Waveform Skewness",
    "win_kurtosis": "Waveform Kurtosis",
    "hjorth_mobility": "Hjorth Mobility",
    "hjorth_complexity": "Hjorth Complexity",
    "zero_crossing_rate": "Zero-Crossing Rate",
    "r_amp_max_median_ratio": "Max / Median R Amplitude Ratio",
    "beat_outlier_fraction": "Morphology Outlier Beat Fraction",
}


def _unwrap_pipeline(estimator: Any) -> Tuple[Any, bool]:
    """Return (sklearn_pipeline, is_calibrated_wrapper)."""
    if hasattr(estimator, "calibrated_classifiers_") and estimator.calibrated_classifiers_:
        inner = getattr(estimator.calibrated_classifiers_[0], "estimator", None)
        if inner is not None:
            return inner, True
    return estimator, False


def _saabas_forest_contributions(
    forest: Any,
    x_transformed: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute exact per-feature Saabas contributions averaged across forest trees.

    Returns ``(mean_base_probs, mean_contributions_matrix)`` where
    ``mean_contributions_matrix`` has shape ``(n_features, n_classes)`` and
    ``mean_base_probs + mean_contributions_matrix.sum(axis=0) == forest_probs``.
    """
    n_features = x_transformed.shape[1]
    n_classes = len(forest.classes_)
    total_base = np.zeros(n_classes, dtype=np.float64)
    total_contrib = np.zeros((n_features, n_classes), dtype=np.float64)

    x_row = x_transformed[0]
    trees = forest.estimators_
    for tree_est in trees:
        t = tree_est.tree_
        children_left = t.children_left
        children_right = t.children_right
        feature = t.feature
        threshold = t.threshold
        values = t.value[:, 0, :]  # (n_nodes, n_classes)

        row_sums = np.maximum(values.sum(axis=1, keepdims=True), 1e-12)
        node_probs = values / row_sums

        node = 0
        total_base += node_probs[0]
        while children_left[node] != children_right[node]:
            f_idx = int(feature[node])
            nxt = int(children_left[node]) if x_row[f_idx] <= threshold[node] else int(children_right[node])
            total_contrib[f_idx] += node_probs[nxt] - node_probs[node]
            node = nxt

    n_trees = max(len(trees), 1)
    return total_base / n_trees, total_contrib / n_trees


def explain_stage1_prediction(
    bundle: Dict[str, Any],
    feature_dict: Dict[str, float],
    probabilities: Dict[str, float],
    target_class: str,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Generate dynamic, honest local feature attribution for a single Stage 1 prediction."""
    feat_names = list(bundle.get("feature_names", FEATURE_NAMES))
    x_raw = np.asarray([[float(feature_dict.get(k, 0.0)) for k in feat_names]], dtype=np.float64)

    est = bundle.get("estimator")
    pipe, is_cal = _unwrap_pipeline(est)

    # Transform through imputer + scaler if Pipeline
    if hasattr(pipe, "named_steps"):
        x_trans = x_raw.copy()
        for step_name, step in pipe.named_steps.items():
            if step_name == "clf":
                clf = step
                break
            x_trans = step.transform(x_trans)
        else:
            clf = pipe
    else:
        x_trans = x_raw
        clf = pipe

    classes = list(getattr(clf, "classes_", bundle.get("classes", [])))
    if target_class not in classes:
        target_class = max(probabilities, key=lambda c: probabilities[c]) if probabilities else (classes[0] if classes else "unknown")

    target_idx = classes.index(target_class) if target_class in classes else 0
    sorted_probs = sorted(probabilities.items(), key=lambda kv: kv[1], reverse=True)
    runner_up_class = sorted_probs[1][0] if len(sorted_probs) > 1 else None
    runner_up_idx = classes.index(runner_up_class) if (runner_up_class and runner_up_class in classes) else None

    supporting: List[Dict[str, Any]] = []
    opposing: List[Dict[str, Any]] = []
    runner_up_reasons: List[Dict[str, Any]] = []
    method_label = "Unavailable"
    base_prob = None

    if hasattr(clf, "estimators_") and hasattr(clf.estimators_[0], "tree_"):
        base_probs, contrib_mat = _saabas_forest_contributions(clf, x_trans)
        base_prob = round(float(base_probs[target_idx]), 4)
        target_contribs = contrib_mat[:, target_idx]
        method_label = "Exact Tree-Path Feature Contribution (Saabas) on 44 model inputs"
        if is_cal:
            method_label += " (pre-calibration ensemble)"

        ranked = sorted(
            range(len(feat_names)),
            key=lambda i: abs(float(target_contribs[i])),
            reverse=True,
        )
        for i in ranked:
            fname = feat_names[i]
            c_val = float(target_contribs[i])
            item = {
                "feature": fname,
                "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                "model_input_value": round(float(feature_dict.get(fname, 0.0)), 4),
                "contribution": round(c_val, 4),
            }
            if c_val > 0.002 and len(supporting) < top_k:
                supporting.append(item)
            elif c_val < -0.002 and len(opposing) < 3:
                opposing.append(item)

        if runner_up_idx is not None:
            margin_vec = target_contribs - contrib_mat[:, runner_up_idx]
            margin_ranked = sorted(range(len(feat_names)), key=lambda i: float(margin_vec[i]), reverse=True)
            for i in margin_ranked[:3]:
                if float(margin_vec[i]) > 0.002:
                    fname = feat_names[i]
                    runner_up_reasons.append({
                        "feature": fname,
                        "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                        "model_input_value": round(float(feature_dict.get(fname, 0.0)), 4),
                        "advantage_over_runner_up": round(float(margin_vec[i]), 4),
                    })
    elif hasattr(clf, "feature_importances_"):
        # Fallback to global importances only if tree decomposition not applicable (e.g. HistGB)
        imps = np.asarray(clf.feature_importances_, dtype=np.float64)
        method_label = "Global Model Feature Importance (non-path fallback)"
        for i in np.argsort(imps)[::-1][:top_k]:
            fname = feat_names[i]
            supporting.append({
                "feature": fname,
                "label": FEATURE_HUMAN_LABELS.get(fname, fname),
                "model_input_value": round(float(feature_dict.get(fname, 0.0)), 4),
                "contribution": round(float(imps[i]), 4),
            })

    return {
        "method": method_label,
        "target_class": target_class,
        "target_display_name": STAGE1_DISPLAY_NAMES.get(target_class, target_class),
        "base_prior_probability": base_prob,
        "runner_up_class": runner_up_class,
        "runner_up_display_name": STAGE1_DISPLAY_NAMES.get(runner_up_class, runner_up_class) if runner_up_class else None,
        "top_supporting_features": supporting,
        "top_opposing_features": opposing,
        "why_not_runner_up": runner_up_reasons,
        "input_scope_note": (
            f"Attribution reflects only the {len(feat_names)} numerical features ingested by the trained classifier. "
            "Standalone PQRST wave amplitudes/intervals (e.g. P-wave, PR, QT/QTc) are measured evidence and are NOT inputs to stage1_v1."
        ),
    }
