"""Offline-trained Stage 1 & Stage 2 model loader and explainable live inference engine."""

import gc
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import numpy as np

from backend.clinical_guidance import build_educational_guidance
from ml.config import (
    DEFAULT_PREPROCESSING,
    POOR_QUALITY_LABEL,
    PreprocessingConfig,
    STAGE1_DISPLAY_NAMES,
    STAGE1_MODEL_DIR,
    STAGE2_DISPLAY_NAMES,
    STAGE2_MODEL_DIR,
    UNCERTAIN_LABEL,
)
from ml.explainability import explain_stage1_prediction
from ml.features import extract_window_features, features_dict_to_vector
from ml.hardware_validation import classify_window_with_uncertainty
from ml.measurements import extract_ecg_measurements
from ml.preprocessing import SQIResult
from ml.stage2_registry import load_stage2_heads


class ModelInferenceEngine:
    """Loads saved offline artifacts and runs explainable, uncertainty-gated inference."""

    def __init__(
        self,
        stage1_dir: Path = STAGE1_MODEL_DIR,
        stage2_dir: Path = STAGE2_MODEL_DIR,
        defer_load: Optional[bool] = None,
    ) -> None:
        self.stage1_dir = stage1_dir
        self.stage2_dir = stage2_dir
        self.bundle: Optional[Dict[str, Any]] = None
        self.stage2_heads: Dict[str, Dict[str, Any]] = {}
        self.preprocessing_config: PreprocessingConfig = DEFAULT_PREPROCESSING
        self.metrics: Optional[Dict[str, Any]] = None
        self.model_card: Optional[Dict[str, Any]] = None
        self._models_loaded: bool = False
        if defer_load is None:
            defer_load = os.getenv("ECG_DEFER_MODEL_LOAD", "0") == "1"
        self._load_metadata()
        if not defer_load:
            self.reload()

    def _load_metadata(self) -> None:
        """Load lightweight preprocessing config, metrics, and model card without unpickling forests."""
        preproc_path = self.stage1_dir / "preprocessing_config.json"
        if preproc_path.exists():
            cfg_dict = json.loads(preproc_path.read_text(encoding="utf-8"))
            valid_fields = {k: v for k, v in cfg_dict.items() if k in PreprocessingConfig.__dataclass_fields__}
            self.preprocessing_config = PreprocessingConfig(**valid_fields)
        else:
            self.preprocessing_config = DEFAULT_PREPROCESSING

        metrics_path = self.stage1_dir / "metrics.json"
        self.metrics = json.loads(metrics_path.read_text(encoding="utf-8")) if metrics_path.exists() else None

        card_path = self.stage1_dir / "model_card.json"
        self.model_card = json.loads(card_path.read_text(encoding="utf-8")) if card_path.exists() else None

    def ensure_loaded(self) -> bool:
        """Load Stage 1 & Stage 2 bundles on demand if deferred at import time."""
        if not self._models_loaded:
            return self.reload()
        return self.bundle is not None

    def reload(self) -> bool:
        """Load or reload saved Stage 1 & Stage 2 artifacts from disk."""
        self._load_metadata()
        model_path = self.stage1_dir / "model.joblib"
        if model_path.exists():
            self.bundle = joblib.load(model_path)
            self._set_single_thread_inference(self.bundle.get("estimator"))
            cfg_dict = self.bundle.get("preprocessing", {})
            valid_fields = {k: v for k, v in cfg_dict.items() if k in PreprocessingConfig.__dataclass_fields__}
            if valid_fields:
                self.preprocessing_config = PreprocessingConfig(**valid_fields)
        else:
            self.bundle = None

        self.stage2_heads = {}
        if os.getenv("ECG_SKIP_STAGE2", "0") != "1":
            raw_heads = load_stage2_heads(self.stage2_dir)
            for target_name, head in raw_heads.items():
                metrics_file = self.stage2_dir / target_name / "metrics.json"
                if metrics_file.exists():
                    m = json.loads(metrics_file.read_text(encoding="utf-8"))
                    per_cls = m.get("test_evaluation", {}).get("per_class", {}).get(target_name, {})
                    if float(per_cls.get("f1_score", 0.0)) > 0.0 and int(per_cls.get("support", 0)) > 0:
                        self._set_single_thread_inference(head.get("estimator"))
                        self.stage2_heads[target_name] = head
        self._models_loaded = True
        gc.collect()
        return self.bundle is not None

    @staticmethod
    def _set_single_thread_inference(estimator: Any) -> None:
        """Ensure tree ensembles use n_jobs=1 and patch SimpleImputer compatibility if needed."""
        if estimator is None:
            return
        if not hasattr(estimator, "_fill_dtype") and hasattr(estimator, "statistics_"):
            estimator._fill_dtype = estimator.statistics_.dtype
        if hasattr(estimator, "n_jobs"):
            estimator.n_jobs = 1
        if hasattr(estimator, "named_steps"):
            for step in estimator.named_steps.values():
                ModelInferenceEngine._set_single_thread_inference(step)
        if hasattr(estimator, "estimator"):
            ModelInferenceEngine._set_single_thread_inference(estimator.estimator)
        if hasattr(estimator, "calibrated_classifiers_"):
            for cc in estimator.calibrated_classifiers_:
                ModelInferenceEngine._set_single_thread_inference(getattr(cc, "estimator", None))

    @property
    def is_loaded(self) -> bool:
        return self.bundle is not None or (self.stage1_dir / "model.joblib").exists()

    @property
    def model_version(self) -> str:
        if self.bundle is not None:
            return str(self.bundle.get("model_version", "stage1_v1"))
        if self.metrics:
            return str(self.metrics.get("model_version", "stage1_v1"))
        return "untrained"

    def predict_window(
        self,
        normalized_window: np.ndarray,
        sqi: SQIResult,
        filtered_window: Optional[np.ndarray] = None,
        units: str = "mV",
        window_label: str = "5.0 s analysis window",
        lead_off: bool = False,
        is_corrupted_window: bool = False,
        missing_ratio: float = 0.0,
    ) -> Dict[str, Any]:
        """Classify a single preprocessed 250 Hz ECG window with measurements, attribution, and guidance."""
        meas_sig = filtered_window if filtered_window is not None else normalized_window
        meas_units = units if filtered_window is not None else "normalized (z-score)"
        measurements = extract_ecg_measurements(
            filtered_signal=meas_sig,
            fs=float(self.preprocessing_config.target_fs),
            sqi=sqi,
            units=meas_units,
            window_label=window_label,
            lead_off=lead_off,
        )

        if is_corrupted_window:
            guidance = build_educational_guidance(
                predicted_class="noisy_signal",
                sqi_acceptable=False,
            )
            return {
                "model_loaded": self.is_loaded,
                "model_version": self.model_version,
                "predicted_class": UNCERTAIN_LABEL,
                "display_name": POOR_QUALITY_LABEL,
                "raw_top_class": None,
                "confidence": 0.0,
                "is_uncertain": True,
                "sqi": sqi.to_dict(),
                "hr_bpm": 0.0,
                "probabilities": {},
                "stage2_findings": [],
                "measurements": measurements,
                "explanation": None,
                "guidance": guidance,
                "reason": (
                    f"Incomplete/corrupted stream window ({missing_ratio:.1%} missing samples); "
                    "not classified as reliable."
                ),
                "limitations": [
                    "Research screening prototype — not for clinical diagnosis or treatment.",
                ],
            }

        if not self._models_loaded:
            self.ensure_loaded()
        if not self.is_loaded or self.bundle is None:
            guidance = build_educational_guidance(predicted_class="uncertain", sqi_acceptable=sqi.is_acceptable)
            return {
                "model_loaded": False,
                "model_version": "untrained",
                "predicted_class": UNCERTAIN_LABEL,
                "display_name": UNCERTAIN_LABEL,
                "raw_top_class": None,
                "confidence": 0.0,
                "is_uncertain": True,
                "sqi": sqi.to_dict(),
                "hr_bpm": measurements["by_key"]["hr_avg"]["value"] or 0.0,
                "probabilities": {},
                "stage2_findings": [],
                "measurements": measurements,
                "explanation": None,
                "guidance": guidance,
                "reason": "No trained Stage 1 model found on disk. Run offline training first.",
                "limitations": [
                    "Research screening prototype — not for clinical diagnosis or treatment.",
                ],
            }

        res = classify_window_with_uncertainty(
            bundle=self.bundle,
            normalized_window=normalized_window,
            sqi_acceptable=sqi.is_acceptable,
            sqi_score=sqi.score,
            sqi_reasons=sqi.reasons,
            config=self.preprocessing_config,
        )
        pred_key = res["predicted_class"]
        if not sqi.is_acceptable:
            display_name = POOR_QUALITY_LABEL
        elif pred_key == "normal_rhythm" and res.get("motion_artifact_detected"):
            display_name = "Pattern consistent with normal sinus rhythm (with motion artifact)"
        else:
            display_name = STAGE1_DISPLAY_NAMES.get(pred_key, pred_key)

        feats = extract_window_features(normalized_window, fs=float(self.preprocessing_config.target_fs))
        explanation: Optional[Dict[str, Any]] = None
        if sqi.is_acceptable and res.get("probabilities"):
            explanation = explain_stage1_prediction(
                bundle=self.bundle,
                feature_dict=feats,
                probabilities=res["probabilities"],
                target_class=res.get("raw_top_class") or pred_key,
            )

        # Optional modular Stage 2 rhythm head evaluations (only on acceptable SQI)
        stage2_findings: List[Dict[str, Any]] = []
        if sqi.is_acceptable and self.stage2_heads:
            X = features_dict_to_vector(feats).reshape(1, -1)
            for target_name, head_bundle in self.stage2_heads.items():
                est = head_bundle["estimator"]
                classes = list(head_bundle["classes"])
                if target_name in classes:
                    pos_idx = classes.index(target_name)
                    prob = float(est.predict_proba(X)[0][pos_idx])
                    if prob >= 0.55:
                        stage2_findings.append({
                            "target": target_name,
                            "display_name": STAGE2_DISPLAY_NAMES.get(target_name, target_name),
                            "probability": round(prob, 4),
                        })

        hr_val = measurements["by_key"]["hr_avg"]["value"] or res.get("hr_bpm", 0.0)
        guidance = build_educational_guidance(
            predicted_class=pred_key,
            raw_top_class=res.get("raw_top_class"),
            stage2_findings=stage2_findings,
            hr_bpm=hr_val,
            sqi_acceptable=sqi.is_acceptable,
        )

        return {
            "model_loaded": True,
            "model_version": self.model_version,
            "predicted_class": pred_key,
            "display_name": display_name,
            "raw_top_class": res.get("raw_top_class"),
            "confidence": res.get("confidence", 0.0),
            "margin": res.get("margin", 0.0),
            "normalized_entropy": res.get("normalized_entropy", 0.0),
            "is_uncertain": res.get("is_uncertain", True),
            "sqi": sqi.to_dict(),
            "hr_bpm": hr_val,
            "probabilities": res.get("probabilities", {}),
            "stage2_findings": stage2_findings,
            "measurements": measurements,
            "explanation": explanation,
            "guidance": guidance,
            "reason": res.get("reason", ""),
            "limitations": [
                "Educational/research single-lead ECG screening prototype — not a clinically validated diagnostic device.",
                "Normal single-lead findings do not rule out all cardiac conditions; uncertain patterns require clinical review.",
            ],
        }
