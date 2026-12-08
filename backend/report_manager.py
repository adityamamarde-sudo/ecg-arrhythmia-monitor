"""Medical-grade patient report, waveform classification report, and heart monitoring trends."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from backend.beat_detection import BeatDetector
from backend.clinical_guidance import EMERGENCY_DISCLAIMER, build_educational_guidance
from backend.emergency_manager import EmergencyManager
from backend.model_inference import ModelInferenceEngine
from backend.patient_manager import PatientManager
from backend.recording_manager import RECORDINGS_DIR, RecordingManager
from backend.signal_processing import SignalProcessor
from ml.config import PROJECT_ROOT, STAGE1_CLASSES, STAGE1_DISPLAY_NAMES, UNCERTAIN_LABEL
from ml.measurements import extract_ecg_measurements
from ml.preprocessing import compute_sqi, preprocess_window

REPORT_CACHE_DIR = PROJECT_ROOT / "data" / "app_storage" / "report_cache"

CLINICAL_REFERENCE_RANGES: Dict[str, Tuple[Optional[float], Optional[float], str]] = {
    "hr_avg": (60.0, 100.0, "60–100 BPM"),
    "hr_min": (50.0, 100.0, "50–100 BPM"),
    "hr_max": (60.0, 120.0, "60–120 BPM"),
    "rr_mean": (600.0, 1000.0, "600–1000 ms"),
    "rr_std": (20.0, 150.0, "20–150 ms"),
    "rr_rmssd": (15.0, 100.0, "15–100 ms"),
    "p_duration": (60.0, 120.0, "60–120 ms"),
    "pr_interval": (120.0, 200.0, "120–200 ms"),
    "qrs_duration": (60.0, 120.0, "< 120 ms"),
    "qt_interval": (320.0, 460.0, "320–460 ms"),
    "qtc_interval": (350.0, 450.0, "350–450 ms"),
    "premature_beat_count": (0.0, 0.0, "0 premature beats"),
    "qrs_morph_variation": (0.0, 0.25, "< 0.25 (1 - corr)"),
    "sqi_score": (0.45, 1.0, ">= 0.45 acceptable"),
}


def annotate_measurements_with_references(measurements: Dict[str, Any]) -> Dict[str, Any]:
    """Attach clinical reference ranges and conservative flags without altering measured values."""
    annotated_items: List[Dict[str, Any]] = []
    for item in measurements.get("items", []):
        key = item.get("key", "")
        val = item.get("value")
        status = item.get("status", "unavailable")
        ref_spec = CLINICAL_REFERENCE_RANGES.get(key)

        if ref_spec:
            lo, hi, ref_label = ref_spec
        else:
            lo, hi, ref_label = None, None, "Lead-dependent (mV)"

        if status == "unavailable" or val is None:
            flag = "Not reliably measurable"
        elif ref_spec is None:
            flag = "Measured (lead-dependent)"
        elif key == "sqi_score":
            flag = "Acceptable" if float(val) >= 0.45 else "Degraded"
        elif key == "premature_beat_count":
            flag = "None detected" if float(val) == 0 else "Present"
        else:
            fval = float(val)
            if lo is not None and fval < lo:
                flag = "Below Reference"
            elif hi is not None and fval > hi:
                flag = "Above Reference"
            else:
                flag = "Within Reference"

        annotated_items.append({
            **item,
            "reference_range": ref_label,
            "clinical_flag": flag,
        })

    return {
        **measurements,
        "items": annotated_items,
        "by_key": {it["key"]: it for it in annotated_items},
    }


class ReportManager:
    """Generates medical-grade waveform classification reports and patient monitoring trends."""

    def __init__(
        self,
        signal_processor: SignalProcessor,
        beat_detector: BeatDetector,
        inference_engine: ModelInferenceEngine,
        patient_manager: PatientManager,
        recording_manager: RecordingManager,
        emergency_manager: EmergencyManager,
        cache_dir: Path = REPORT_CACHE_DIR,
    ) -> None:
        self.signal_processor = signal_processor
        self.beat_detector = beat_detector
        self.inference_engine = inference_engine
        self.patient_manager = patient_manager
        self.recording_manager = recording_manager
        self.emergency_manager = emergency_manager
        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cached_session_report(self, session: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        sid = Path(str(session.get("session_id", ""))).name
        if not sid:
            return None
        cache_path = self.cache_dir / f"{sid}.json"
        if not cache_path.exists():
            return None
        try:
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            if (
                cached.get("_cache_saved_at_utc") == session.get("saved_at_utc")
                and cached.get("_cache_model_version") == self.inference_engine.model_version
            ):
                return cached
        except Exception:
            return None
        return None

    def _save_cached_session_report(self, session: Dict[str, Any], report: Dict[str, Any]) -> None:
        sid = Path(str(session.get("session_id", ""))).name
        if not sid:
            return
        cache_path = self.cache_dir / f"{sid}.json"
        payload = {
            **report,
            "_cache_saved_at_utc": session.get("saved_at_utc"),
            "_cache_model_version": self.inference_engine.model_version,
        }
        cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def generate_session_report(self, session_id: str, force_refresh: bool = False) -> Dict[str, Any]:
        """Generate a complete medical-grade waveform classification report for a saved session."""
        session = self.recording_manager.get_session(session_id)
        if session is None:
            raise FileNotFoundError(f"Recording session '{session_id}' not found")

        if not force_refresh:
            cached = self._get_cached_session_report(session)
            if cached is not None:
                # Refresh dynamic patient/emergency details without re-running ML inference
                pid = str(session.get("patient_id") or "")
                cached["patient"] = self.patient_manager.get_patient(pid) or {
                    "patient_id": pid,
                    "display_alias": pid,
                    "age_group": "unspecified",
                    "sex": "unspecified",
                    "consent_status": "unknown",
                    "notes": "",
                }
                cached["emergency_events"] = [
                    e
                    for e in self.emergency_manager.list_logs(patient_id=pid, limit=50)
                    if (session.get("start_timestamp") or "") <= (e.get("timestamp_utc") or "") <= (session.get("end_timestamp") or "9999")
                ]
                return cached

        pid = str(session.get("patient_id") or "")
        patient = self.patient_manager.get_patient(pid) or {
            "patient_id": pid,
            "display_alias": pid,
            "age_group": "unspecified",
            "sex": "unspecified",
            "consent_status": "unknown",
            "notes": "",
        }

        raw_samples = np.asarray(session.get("samples_mv") or [], dtype=np.float64)
        orig_fs = float(session.get("sampling_frequency") or 250.0)
        cfg = self.signal_processor.config
        target_fs = float(cfg.target_fs)

        if raw_samples.size >= 16:
            filtered_250 = self.signal_processor.process_full_recording(raw_samples, orig_fs=orig_fs)
        else:
            filtered_250 = raw_samples.copy()

        full_sqi = compute_sqi(raw_samples, filtered_250, fs=target_fs) if filtered_250.size >= 32 else None
        full_meas = extract_ecg_measurements(
            filtered_signal=filtered_250,
            fs=target_fs,
            sqi=full_sqi,
            units="mV",
            window_label=f"Full session ({session.get('duration_sec', 0)} s)",
        )
        annotated_meas = annotate_measurements_with_references(full_meas)

        # Window-by-window waveform classification across the saved session
        win_orig = int(round(orig_fs * cfg.window_seconds))
        step_sec = cfg.step_seconds if (raw_samples.size / max(orig_fs, 1.0)) <= 90.0 else cfg.window_seconds
        step_orig = max(1, int(round(orig_fs * step_sec)))

        windows: List[Dict[str, Any]] = []
        class_counts: Counter[str] = Counter()
        prob_accum: Dict[str, List[float]] = {c: [] for c in STAGE1_CLASSES}
        stage2_agg: Dict[str, Dict[str, Any]] = {}
        rep_win: Optional[Dict[str, Any]] = None
        best_strip_start_250 = 0
        best_strip_score = -1.0

        if raw_samples.size >= win_orig:
            starts = list(range(0, raw_samples.size - win_orig + 1, step_orig))
            # Cap extremely long recordings at 120 evenly spaced windows so report generation stays < 1s
            if len(starts) > 120:
                idxs = np.linspace(0, len(starts) - 1, 120, dtype=int)
                starts = [starts[i] for i in idxs]

            for w_idx, start in enumerate(starts):
                end = start + win_orig
                seg = raw_samples[start:end]
                s_sec = round(start / orig_fs, 2)
                e_sec = round(end / orig_fs, 2)
                filt_win, norm, sqi = preprocess_window(seg, orig_fs=orig_fs, config=cfg)
                pred = self.inference_engine.predict_window(
                    norm,
                    sqi=sqi,
                    filtered_window=filt_win,
                    units="mV",
                    window_label=f"5.0 s ({s_sec}–{e_sec} s)",
                )
                p_cls = pred["predicted_class"]
                class_counts[p_cls] += 1

                for c_id, p_val in (pred.get("probabilities") or {}).items():
                    if c_id in prob_accum:
                        prob_accum[c_id].append(float(p_val))

                for s2 in pred.get("stage2_findings") or []:
                    t = s2["target"]
                    if t not in stage2_agg:
                        stage2_agg[t] = {
                            "target": t,
                            "display_name": s2.get("display_name", t),
                            "window_count": 0,
                            "max_probability": 0.0,
                        }
                    stage2_agg[t]["window_count"] += 1
                    stage2_agg[t]["max_probability"] = max(
                        stage2_agg[t]["max_probability"],
                        float(s2.get("probability", 0.0)),
                    )

                urg = ((pred.get("guidance") or {}).get("urgency") or {}).get("level", "routine_followup")
                windows.append({
                    "window_index": w_idx,
                    "start_sec": s_sec,
                    "end_sec": e_sec,
                    "predicted_class": p_cls,
                    "display_name": pred.get("display_name", p_cls),
                    "confidence": round(float(pred.get("confidence", 0.0)), 4),
                    "sqi_score": round(float(sqi.score), 3),
                    "sqi_acceptable": bool(sqi.is_acceptable),
                    "hr_bpm": round(float(pred.get("hr_bpm") or 0.0), 1),
                    "stage2_findings": pred.get("stage2_findings") or [],
                    "urgency_level": urg,
                    "reason": pred.get("reason", ""),
                    "_full_pred": pred,
                })

                strip_rank = float(sqi.score) + (0.25 if urg == "emergency_warning" else 0.0)
                if strip_rank > best_strip_score:
                    best_strip_score = strip_rank
                    best_strip_start_250 = int(round((start / orig_fs) * target_fs))

        dominant_class = (
            class_counts.most_common(1)[0][0]
            if class_counts
            else str(session.get("dominant_class") or UNCERTAIN_LABEL)
        )
        # Prefer representative window matching dominant class (or highest urgency if critical)
        rep_entry = next(
            (w for w in windows if w["urgency_level"] == "emergency_warning"),
            next((w for w in windows if w["predicted_class"] == dominant_class), windows[0] if windows else None),
        )
        rep_win = rep_entry["_full_pred"] if rep_entry else None

        # Strip raw _full_pred before returning/caching compact windows list
        compact_windows = [
            {k: v for k, v in w.items() if k != "_full_pred"}
            for w in windows
        ]

        # Build 10-second calibrated ECG strip (2500 samples @ 250 Hz) with exact beat/PQRST markers
        strip_len = int(round(10.0 * target_fs))
        if filtered_250.size <= strip_len:
            strip_start = 0
        else:
            strip_start = max(0, min(best_strip_start_250, filtered_250.size - strip_len))
        strip_sig = filtered_250[strip_start : strip_start + strip_len]
        strip_sqi = compute_sqi(strip_sig, strip_sig, fs=target_fs) if strip_sig.size >= 32 else None
        strip_meas = (
            extract_ecg_measurements(
                filtered_signal=strip_sig,
                fs=target_fs,
                sqi=strip_sqi,
                units="mV",
                window_label="10.0 s diagnostic print strip",
            )
            if strip_sig.size >= 32
            else {"wave_markers": {}, "abnormal_beat_indices": []}
        )

        mean_conf = (
            round(float(np.mean([w["confidence"] for w in compact_windows])), 4)
            if compact_windows
            else float(session.get("mean_confidence") or 0.0)
        )
        mean_sqi = (
            round(float(np.mean([w["sqi_score"] for w in compact_windows])), 4)
            if compact_windows
            else (round(float(full_sqi.score), 4) if full_sqi else 0.0)
        )

        total_w = max(1, len(compact_windows))
        class_distribution = [
            {
                "class_id": cls_id,
                "display_name": STAGE1_DISPLAY_NAMES.get(cls_id, cls_id),
                "window_count": cnt,
                "percent": round((cnt / total_w) * 100.0, 1),
            }
            for cls_id, cnt in class_counts.most_common()
        ]
        mean_probs = {
            c_id: round(float(np.mean(vals)), 4)
            for c_id, vals in prob_accum.items()
            if vals
        }

        hr_val = annotated_meas["by_key"]["hr_avg"]["value"]
        stage2_list = sorted(stage2_agg.values(), key=lambda x: x["max_probability"], reverse=True)
        guidance = build_educational_guidance(
            predicted_class=dominant_class,
            stage2_findings=stage2_list,
            hr_bpm=hr_val,
            sqi_acceptable=(mean_sqi >= cfg.min_sqi_score) if compact_windows else bool(full_sqi and full_sqi.is_acceptable),
        )
        if session.get("latest_guidance") and not compact_windows:
            guidance = session["latest_guidance"]

        critical_triggered = (
            guidance.get("urgency", {}).get("level") == "emergency_warning"
            or any(w["urgency_level"] == "emergency_warning" for w in compact_windows)
            or any(s["target"] in ("ventricular_fibrillation", "ventricular_tachycardia") for s in stage2_list)
        )

        explanation = (rep_win.get("explanation") if rep_win else None) or session.get("latest_explanation")

        # Clinical screening narrative (conservative, grounded strictly in measurements)
        meas_k = annotated_meas["by_key"]
        impression_lines: List[str] = [
            f"Primary single-lead waveform pattern: {STAGE1_DISPLAY_NAMES.get(dominant_class, dominant_class)} "
            f"across {len(compact_windows)} analyzed 5-second windows (mean confidence {mean_conf:.1%}, mean SQI {mean_sqi:.0%}).",
            f"Ventricular rate: Avg {meas_k['hr_avg']['display_value']} "
            f"(Range: {meas_k['hr_min']['display_value']} – {meas_k['hr_max']['display_value']}); "
            f"QRS {meas_k['qrs_duration']['display_value']}, PR {meas_k['pr_interval']['display_value']}, "
            f"QTc {meas_k['qtc_interval']['display_value']}.",
        ]
        if stage2_list:
            s2_txt = ", ".join(f"{s['display_name']} ({s['window_count']} win, peak {s['max_probability']:.0%})" for s in stage2_list)
            impression_lines.append(f"Stage 2 high-acuity rhythm flags detected: {s2_txt}.")
        if critical_triggered:
            impression_lines.append(
                "URGENT SCREENING FLAG: High-acuity pattern or extreme heart rate triggered an emergency-level screening warning. "
                "Immediate 12-lead ECG and clinical evaluation are advised."
            )
        else:
            impression_lines.append(
                "Note: Single-lead screening cannot rule out myocardial ischemia/infarction or intermittent arrhythmias; "
                "correlate clinically with patient symptoms and a 12-lead ECG."
            )

        emergencies = [
            e
            for e in self.emergency_manager.list_logs(patient_id=pid, limit=50)
            if (session.get("start_timestamp") or "") <= (e.get("timestamp_utc") or "") <= (session.get("end_timestamp") or "9999")
        ]

        report = {
            "report_id": f"RPT-{session.get('session_id')}",
            "report_type": "waveform_classification_report",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "patient": patient,
            "session": {
                "session_id": session.get("session_id"),
                "device_id": session.get("device_id"),
                "source_mode": session.get("source_mode"),
                "start_timestamp": session.get("start_timestamp"),
                "end_timestamp": session.get("end_timestamp"),
                "duration_sec": session.get("duration_sec"),
                "sampling_frequency": orig_fs,
                "target_fs_hz": target_fs,
                "lead_configuration": session.get("lead_configuration"),
                "sample_count": session.get("sample_count"),
                "filter_settings": (
                    f"Bandpass {cfg.bandpass_low_hz}–{cfg.bandpass_high_hz} Hz (order {cfg.filter_order})"
                    + (f" + Notch {cfg.notch_freq_hz} Hz" if cfg.apply_notch else "")
                ),
                "model_version": self.inference_engine.model_version,
                "missing_data_indicators": session.get("missing_data_indicators") or {},
                "warnings": session.get("warnings") or [],
            },
            "classification_summary": {
                "dominant_class": dominant_class,
                "dominant_display_name": STAGE1_DISPLAY_NAMES.get(dominant_class, dominant_class),
                "mean_confidence": mean_conf,
                "mean_sqi": mean_sqi,
                "windows_analyzed": len(compact_windows),
                "class_distribution": class_distribution,
                "mean_class_probabilities": mean_probs,
                "stage2_detections": stage2_list,
                "urgency": guidance.get("urgency"),
                "critical_alert_triggered": critical_triggered,
                "clinical_impression": impression_lines,
            },
            "measurements": annotated_meas,
            "waveform_strip": {
                "start_sec": round(strip_start / target_fs, 2),
                "duration_sec": round(strip_sig.size / target_fs, 2),
                "fs_hz": target_fs,
                "units": "mV",
                "paper_speed_mm_s": 25,
                "gain_mm_mv": 10,
                "samples_filtered": [round(float(v), 5) for v in strip_sig.tolist()],
                "wave_markers": strip_meas.get("wave_markers") or {},
                "abnormal_beat_indices": strip_meas.get("abnormal_beat_indices") or [],
            },
            "windows": compact_windows,
            "explainability": explanation,
            "clinical_guidance": guidance,
            "events": session.get("events") or [],
            "emergency_events": emergencies,
            "disclaimer": (
                "MEDICAL SCREENING NOTICE: This single-lead ECG report is generated by an educational/research "
                "screening prototype (ESP32 + AD8232). It is NOT a standalone clinical diagnosis and CANNOT rule out "
                "myocardial infarction (heart attack). Confirm all findings with a standard 12-lead ECG and licensed clinician. "
                + EMERGENCY_DISCLAIMER
            ),
        }

        self._save_cached_session_report(session, report)
        return report

    def generate_patient_report(
        self,
        patient_id: str,
        selected_session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Generate longitudinal heart monitoring trends + comprehensive patient medical report."""
        patient = self.patient_manager.get_patient(patient_id)
        if patient is None:
            raise FileNotFoundError(f"Patient '{patient_id}' not found")

        sessions_meta = self.recording_manager.list_sessions(patient_id=patient_id)
        # Sort chronologically oldest -> newest for trend plots
        sessions_meta.sort(key=lambda s: str(s.get("start_timestamp") or ""))

        session_reports: List[Dict[str, Any]] = []
        for s_meta in sessions_meta:
            try:
                rpt = self.generate_session_report(str(s_meta["session_id"]))
                session_reports.append(rpt)
            except Exception:
                continue

        selected_report: Optional[Dict[str, Any]] = None
        if selected_session_id:
            selected_report = next(
                (r for r in session_reports if r["session"]["session_id"] == selected_session_id),
                None,
            )
        if selected_report is None and session_reports:
            selected_report = session_reports[-1]  # Latest session

        session_series: List[Dict[str, Any]] = []
        agg_rhythm_counts: Counter[str] = Counter()
        total_monitored_sec = 0.0
        total_events = 0

        for rpt in session_reports:
            sess = rpt["session"]
            cs = rpt["classification_summary"]
            mk = rpt["measurements"]["by_key"]
            dur = float(sess.get("duration_sec") or 0.0)
            total_monitored_sec += dur
            total_events += len(rpt.get("events") or [])

            for cd in cs.get("class_distribution") or []:
                agg_rhythm_counts[cd["class_id"]] += int(cd["window_count"])

            session_series.append({
                "session_id": sess["session_id"],
                "start_timestamp": sess["start_timestamp"],
                "duration_sec": dur,
                "dominant_class": cs["dominant_class"],
                "dominant_display_name": cs["dominant_display_name"],
                "mean_confidence": cs["mean_confidence"],
                "mean_sqi": cs["mean_sqi"],
                "hr_avg": mk["hr_avg"]["value"],
                "hr_min": mk["hr_min"]["value"],
                "hr_max": mk["hr_max"]["value"],
                "rr_std": mk["rr_std"]["value"],
                "rr_rmssd": mk["rr_rmssd"]["value"],
                "pr_interval": mk["pr_interval"]["value"],
                "qrs_duration": mk["qrs_duration"]["value"],
                "qt_interval": mk["qt_interval"]["value"],
                "qtc_interval": mk["qtc_interval"]["value"],
                "premature_beat_count": mk["premature_beat_count"]["value"],
                "urgency_level": (cs.get("urgency") or {}).get("level", "routine_followup"),
                "event_count": len(rpt.get("events") or []),
            })

        intra_session_series: List[Dict[str, Any]] = []
        if selected_report:
            for w in selected_report.get("windows") or []:
                intra_session_series.append({
                    "window_index": w["window_index"],
                    "start_sec": w["start_sec"],
                    "end_sec": w["end_sec"],
                    "hr_bpm": w["hr_bpm"] if w["hr_bpm"] and w["hr_bpm"] > 0 else None,
                    "sqi_score": round(float(w["sqi_score"]) * 100.0, 1),
                    "confidence": round(float(w["confidence"]) * 100.0, 1),
                    "predicted_class": w["predicted_class"],
                    "display_name": w["display_name"],
                    "urgency_level": w["urgency_level"],
                })

        total_windows = max(1, sum(agg_rhythm_counts.values()))
        rhythm_burden = [
            {
                "class_id": cls_id,
                "display_name": STAGE1_DISPLAY_NAMES.get(cls_id, cls_id),
                "window_count": cnt,
                "percent": round((cnt / total_windows) * 100.0, 1),
            }
            for cls_id, cnt in agg_rhythm_counts.most_common()
        ]

        hr_vals = [p["hr_avg"] for p in session_series if p["hr_avg"] is not None]
        sdnn_vals = [p["rr_std"] for p in session_series if p["rr_std"] is not None]
        rmssd_vals = [p["rr_rmssd"] for p in session_series if p["rr_rmssd"] is not None]
        qtc_vals = [p["qtc_interval"] for p in session_series if p["qtc_interval"] is not None]
        sqi_vals = [p["mean_sqi"] for p in session_series if p["mean_sqi"] is not None]
        pvc_total = sum(int(p["premature_beat_count"] or 0) for p in session_series)

        emergency_logs = self.emergency_manager.list_logs(patient_id=patient_id, limit=50)

        hr_delta = round(hr_vals[-1] - hr_vals[0], 1) if len(hr_vals) >= 2 else None
        dominant_longitudinal = rhythm_burden[0]["class_id"] if rhythm_burden else None

        insights: List[str] = []
        if not session_series:
            insights.append("No saved ECG monitoring sessions recorded yet for this patient.")
        else:
            if len(session_series) == 1:
                insights.append(
                    "Single monitoring session recorded so far; intra-session 5-second window trends are shown below alongside session baseline."
                )
            else:
                insights.append(
                    f"Longitudinal monitoring spans {len(session_series)} sessions totaling {round(total_monitored_sec / 60.0, 1)} minutes."
                )
            if hr_vals:
                insights.append(
                    f"Heart rate across sessions averaged {round(float(np.mean(hr_vals)), 1)} BPM "
                    f"(session means range {min(hr_vals):.1f}–{max(hr_vals):.1f} BPM"
                    + (f", baseline-to-latest change {hr_delta:+.1f} BPM" if hr_delta is not None else "")
                    + ")."
                )
            if sdnn_vals:
                insights.append(
                    f"Heart rate variability (SDNN) averaged {round(float(np.mean(sdnn_vals)), 1)} ms"
                    + (f" (RMSSD mean {round(float(np.mean(rmssd_vals)), 1)} ms)." if rmssd_vals else ".")
                )
            if qtc_vals and max(qtc_vals) > 450.0:
                insights.append(
                    f"Note: QTc interval reached {max(qtc_vals):.1f} ms (> 450 ms reference) in at least one session — confirm with 12-lead ECG."
                )
            if pvc_total > 0:
                insights.append(f"Total premature beats flagged across sessions: {pvc_total}.")
            if emergency_logs:
                insights.append(
                    f"{len(emergency_logs)} emergency escalation event(s) logged for this patient."
                )

        return {
            "report_id": f"PTRPT-{patient_id}-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M')}",
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "patient": patient,
            "trends": {
                "session_count": len(session_series),
                "total_monitored_sec": round(total_monitored_sec, 1),
                "summary_kpis": {
                    "mean_hr_bpm": round(float(np.mean(hr_vals)), 1) if hr_vals else None,
                    "min_session_hr_bpm": round(float(min(hr_vals)), 1) if hr_vals else None,
                    "max_session_hr_bpm": round(float(max(hr_vals)), 1) if hr_vals else None,
                    "hr_delta_bpm": hr_delta,
                    "mean_sdnn_ms": round(float(np.mean(sdnn_vals)), 1) if sdnn_vals else None,
                    "mean_rmssd_ms": round(float(np.mean(rmssd_vals)), 1) if rmssd_vals else None,
                    "mean_qtc_ms": round(float(np.mean(qtc_vals)), 1) if qtc_vals else None,
                    "mean_sqi_percent": round(float(np.mean(sqi_vals)) * 100.0, 1) if sqi_vals else None,
                    "total_premature_beats": pvc_total,
                    "total_screening_events": total_events,
                    "total_emergency_events": len(emergency_logs),
                    "dominant_longitudinal_class": dominant_longitudinal,
                    "dominant_longitudinal_display": (
                        STAGE1_DISPLAY_NAMES.get(dominant_longitudinal, dominant_longitudinal)
                        if dominant_longitudinal
                        else "No sessions"
                    ),
                },
                "session_series": session_series,
                "intra_session_series": intra_session_series,
                "rhythm_burden": rhythm_burden,
                "clinical_trend_notes": insights,
            },
            "selected_waveform_report": selected_report,
            "emergency_events": emergency_logs,
            "disclaimer": (
                "Educational/research cardiac monitoring summary — not a standalone clinical diagnosis. "
                + EMERGENCY_DISCLAIMER
            ),
        }
