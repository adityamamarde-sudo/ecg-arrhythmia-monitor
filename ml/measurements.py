"""PQRST wave delineation and measured ECG feature extraction with explicit reliability status.

Never invents measurements. Every output item carries:
- value (float | None)
- display_value (str, e.g. "Not reliably measurable" when unavailable)
- unit (mV, ms, BPM, count, score)
- status ("reliable" | "uncertain" | "unavailable")
- method / definition note
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from ml.features import detect_r_peaks
from ml.preprocessing import SQIResult


def _make_item(
    key: str,
    group: str,
    label: str,
    value: Optional[float],
    unit: str,
    status: str,
    method: str,
    precision: int = 2,
) -> Dict[str, Any]:
    if value is None or not np.isfinite(value) or status == "unavailable":
        return {
            "key": key,
            "group": group,
            "label": label,
            "value": None,
            "display_value": "Not reliably measurable",
            "unit": unit,
            "status": "unavailable",
            "method": method,
        }
    rounded = round(float(value), precision)
    return {
        "key": key,
        "group": group,
        "label": label,
        "value": rounded,
        "display_value": f"{rounded} {unit}".strip(),
        "unit": unit,
        "status": status,
        "method": method,
    }


def extract_ecg_measurements(
    filtered_signal: np.ndarray,
    fs: float = 250.0,
    sqi: Optional[SQIResult] = None,
    units: str = "mV",
    window_label: str = "5.0 s analysis window",
    lead_off: bool = False,
) -> Dict[str, Any]:
    """Measure ECG amplitudes, durations, intervals, rate, rhythm, beat features, and quality.

    Uses ``filtered_signal`` in physical units (mV or AD8232 estimated mV) — NOT
    z-scored amplitude — so amplitude measurements remain physically interpretable.
    """
    sig = np.nan_to_num(np.asarray(filtered_signal, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = sig.size
    baseline_method = "TP/PR-segment median isoelectric baseline"
    qtc_method = "Bazett (QT / sqrt(RR_sec))"

    # Detect R-peaks on median-centered signal
    centered = sig - float(np.median(sig)) if n else sig
    r_peaks = detect_r_peaks(centered, fs=fs)

    sqi_score = float(sqi.score) if sqi is not None else 0.0
    sqi_ok = bool(sqi.is_acceptable) if sqi is not None else (n >= int(fs * 2) and not lead_off)
    unreliable_flags = list(sqi.reasons) if sqi is not None else []
    if lead_off and "Lead-off active" not in " ".join(unreliable_flags):
        unreliable_flags.append("AD8232 lead-off active")

    # Rate & Rhythm from RR intervals
    rr_ms = np.diff(r_peaks) * (1000.0 / float(fs)) if r_peaks.size >= 2 else np.array([], dtype=np.float64)
    # Filter physiologically implausible RR (<220ms or >2500ms) only for status check
    valid_rr = rr_ms[(rr_ms >= 220.0) & (rr_ms <= 2500.0)] if rr_ms.size else rr_ms

    premature_indices: List[int] = []
    if rr_ms.size >= 2:
        med_rr = float(np.median(rr_ms))
        for i, rr in enumerate(rr_ms):
            if rr < 0.80 * med_rr:
                premature_indices.append(int(r_peaks[i + 1]))

    if sqi_ok and valid_rr.size >= 1:
        mean_rr = float(np.mean(rr_ms))
        median_rr = float(np.median(rr_ms))
        rr_std = float(np.std(rr_ms)) if rr_ms.size >= 2 else 0.0
        diffs = np.diff(rr_ms) if rr_ms.size >= 2 else np.array([0.0])
        rmssd = float(np.sqrt(np.mean(diffs ** 2))) if rr_ms.size >= 2 else 0.0
        rr_cv = rr_std / max(mean_rr, 1e-6)
        avg_hr = 60000.0 / max(mean_rr, 150.0)
        min_hr = 60000.0 / max(float(np.max(rr_ms)), 150.0)
        max_hr = 60000.0 / max(float(np.min(rr_ms)), 150.0)
        rate_status = "reliable" if valid_rr.size >= 2 and valid_rr.size == rr_ms.size else "uncertain"
    else:
        mean_rr = median_rr = rr_std = rmssd = rr_cv = None
        avg_hr = min_hr = max_hr = None
        rate_status = "unavailable"

    # Beat-aligned median template for PQRST delineation
    pre = int(round(0.28 * fs))
    post = int(round(0.44 * fs))
    beats: List[np.ndarray] = []
    beat_r_list: List[int] = []
    for r in r_peaks:
        if r - pre >= 0 and r + post <= n:
            beats.append(sig[r - pre : r + post])
            beat_r_list.append(int(r))

    morph_outlier_indices: List[int] = []
    qrs_morph_var: Optional[float] = None
    template_corr_mean = 0.0

    if len(beats) >= 2:
        mat = np.vstack(beats)
        template = np.median(mat, axis=0)
        t_norm = float(np.linalg.norm(template))
        corrs: List[float] = []
        for idx_b, bw in enumerate(mat):
            b_norm = float(np.linalg.norm(bw))
            c = float(np.dot(bw, template) / (t_norm * b_norm)) if t_norm > 1e-6 and b_norm > 1e-6 else 0.0
            corrs.append(c)
            if c < 0.72:
                morph_outlier_indices.append(beat_r_list[idx_b])
        template_corr_mean = float(np.mean(corrs))
        qrs_morph_var = float(1.0 - template_corr_mean)
    elif len(beats) == 1:
        template = beats[0]
        template_corr_mean = 1.0
        qrs_morph_var = 0.0
    else:
        template = np.array([], dtype=np.float64)

    # Delineate P, Q, R, S, T on median beat ONLY when SQI is acceptable and template exists
    p_amp = q_amp = r_amp = s_amp = t_amp = None
    p_dur = qrs_dur = pr_int = qt_int = qtc_int = None
    p_status = qrs_status = t_status = qt_status = "unavailable"
    wave_markers: Dict[str, List[int]] = {"r_peaks": [int(x) for x in r_peaks.tolist()], "p_peaks": [], "q_points": [], "s_points": [], "t_peaks": []}

    if sqi_ok and template.size == (pre + post) and len(beats) >= 2:
        r_rel = pre
        # Isoelectric baseline from quiet TP/PR zone (first 50ms of template window)
        base_seg = template[: max(4, int(round(0.06 * fs)))]
        baseline = float(np.median(base_seg))
        base_mad = max(float(np.median(np.abs(base_seg - baseline))) * 1.4826, 1e-4)
        tw = template - baseline

        r_val = float(tw[r_rel])
        r_sign = 1.0 if r_val >= 0 else -1.0
        r_amp = float(abs(r_val))

        # Q and S points around R
        q_lo = max(0, r_rel - int(round(0.065 * fs)))
        q_hi = max(q_lo + 1, r_rel - int(round(0.008 * fs)))
        s_lo = min(tw.size - 1, r_rel + int(round(0.008 * fs)))
        s_hi = min(tw.size, r_rel + int(round(0.075 * fs)))

        q_rel = q_lo + int(np.argmin(tw[q_lo:q_hi] * r_sign))
        s_rel = s_lo + int(np.argmin(tw[s_lo:s_hi] * r_sign))
        q_amp = float(abs(tw[q_rel]))
        s_amp = float(abs(tw[s_rel]))

        # QRS onset and offset where absolute slope/amplitude drops toward baseline
        qrs_on = q_rel
        while qrs_on > max(0, r_rel - int(round(0.11 * fs))) and abs(tw[qrs_on]) > max(0.08 * r_amp, 2.0 * base_mad):
            qrs_on -= 1
        qrs_off = s_rel
        while qrs_off < min(tw.size - 1, r_rel + int(round(0.12 * fs))) and abs(tw[qrs_off]) > max(0.08 * r_amp, 2.0 * base_mad):
            qrs_off += 1
        qrs_dur_est = (qrs_off - qrs_on) * (1000.0 / float(fs))

        if 40.0 <= qrs_dur_est <= 210.0 and template_corr_mean >= 0.65:
            qrs_dur = qrs_dur_est
            qrs_status = "reliable" if template_corr_mean >= 0.78 else "uncertain"
            for br in beat_r_list:
                wave_markers["q_points"].append(int(br - (r_rel - q_rel)))
                wave_markers["s_points"].append(int(br + (s_rel - r_rel)))
        else:
            qrs_status = "uncertain"

        # P-wave search in [R - 250ms, R - 55ms] — ONLY if RR not chaotic (rules out AFib false P-waves)
        p_lo = max(0, r_rel - int(round(0.25 * fs)))
        p_hi = max(p_lo + 4, qrs_on - int(round(0.015 * fs)))
        rr_chaotic = (rr_cv is not None and rr_cv >= 0.22)
        if not rr_chaotic and p_hi > p_lo + 4 and template_corr_mean >= 0.72:
            p_seg = tw[p_lo:p_hi]
            p_peak_local = int(np.argmax(np.abs(p_seg)))
            p_peak_val = float(abs(p_seg[p_peak_local]))
            if p_peak_val >= max(2.5 * base_mad, 0.03 * r_amp):
                p_rel = p_lo + p_peak_local
                p_on = p_rel
                while p_on > p_lo and abs(tw[p_on]) > 0.30 * p_peak_val:
                    p_on -= 1
                p_off = p_rel
                while p_off < p_hi - 1 and abs(tw[p_off]) > 0.30 * p_peak_val:
                    p_off += 1
                p_dur_est = (p_off - p_on) * (1000.0 / float(fs))
                pr_est = (qrs_on - p_on) * (1000.0 / float(fs))
                if 40.0 <= p_dur_est <= 160.0 and 80.0 <= pr_est <= 320.0:
                    p_amp = p_peak_val
                    p_dur = p_dur_est
                    pr_int = pr_est
                    p_status = "reliable" if (sqi_score >= 0.70 and template_corr_mean >= 0.85) else "uncertain"
                    for br in beat_r_list:
                        wave_markers["p_peaks"].append(int(br - (r_rel - p_rel)))

        # T-wave search in [R + 100ms, min(end, R + 0.60*median_rr)]
        max_t_ms = min(420.0, 0.58 * median_rr) if median_rr else 400.0
        t_lo = min(tw.size - 2, qrs_off + int(round(0.04 * fs)))
        t_hi = min(tw.size, r_rel + int(round((max_t_ms / 1000.0) * fs)))
        if t_hi > t_lo + 6 and template_corr_mean >= 0.70:
            t_seg = tw[t_lo:t_hi]
            t_peak_local = int(np.argmax(np.abs(t_seg)))
            t_peak_val = float(abs(t_seg[t_peak_local]))
            if t_peak_val >= max(2.5 * base_mad, 0.04 * r_amp):
                t_rel = t_lo + t_peak_local
                t_amp = t_peak_val
                t_status = "reliable" if (sqi_score >= 0.70 and template_corr_mean >= 0.82) else "uncertain"
                for br in beat_r_list:
                    wave_markers["t_peaks"].append(int(br + (t_rel - r_rel)))

                # T-offset for QT / QTc only when HR <= 130 and RR is stable
                t_end = t_rel
                while t_end < t_hi - 1 and abs(tw[t_end]) > 0.22 * t_peak_val:
                    t_end += 1
                qt_est = (t_end - qrs_on) * (1000.0 / float(fs))
                if not rr_chaotic and median_rr and (avg_hr or 0) <= 130.0 and 220.0 <= qt_est <= 580.0 and t_end < t_hi - 2:
                    qt_int = qt_est
                    qtc_int = qt_est / float(np.sqrt(median_rr / 1000.0))
                    qt_status = "reliable" if (sqi_score >= 0.75 and template_corr_mean >= 0.85) else "uncertain"

    abnormal_beats = sorted(set(premature_indices) | set(morph_outlier_indices))
    premature_count = len(premature_indices)
    amp_qrs_status = qrs_status if r_amp is not None else "unavailable"

    items: List[Dict[str, Any]] = [
        # Rate
        _make_item("hr_avg", "Rate", "Average Heart Rate", avg_hr, "BPM", rate_status, f"60000 / mean RR over {window_label}", 1),
        _make_item("hr_min", "Rate", "Minimum Heart Rate", min_hr, "BPM", rate_status, f"60000 / max RR over {window_label}", 1),
        _make_item("hr_max", "Rate", "Maximum Heart Rate", max_hr, "BPM", rate_status, f"60000 / min RR over {window_label}", 1),
        # Rhythm
        _make_item("rr_mean", "Rhythm", "Mean RR Interval", mean_rr, "ms", rate_status, f"Mean consecutive R-R interval over {window_label}", 1),
        _make_item("rr_std", "Rhythm", "RR Std Dev (SDNN)", rr_std, "ms", rate_status, f"SD of R-R intervals over {window_label}", 1),
        _make_item("rr_rmssd", "Rhythm", "RR Variability (RMSSD)", rmssd, "ms", rate_status, f"Root mean square of successive RR differences over {window_label}", 1),
        # Amplitudes
        _make_item("p_amp", "Amplitudes", "P-Wave Amplitude", p_amp, units, p_status, baseline_method, 3),
        _make_item("q_amp", "Amplitudes", "Q-Wave Amplitude", q_amp, units, amp_qrs_status, baseline_method, 3),
        _make_item("r_amp", "Amplitudes", "R-Wave Amplitude", r_amp, units, amp_qrs_status, baseline_method, 3),
        _make_item("s_amp", "Amplitudes", "S-Wave Amplitude", s_amp, units, amp_qrs_status, baseline_method, 3),
        _make_item("t_amp", "Amplitudes", "T-Wave Amplitude", t_amp, units, t_status, baseline_method, 3),
        # Durations & Intervals
        _make_item("p_duration", "Durations", "P-Wave Duration", p_dur, "ms", p_status, "Median beat P-wave threshold width", 1),
        _make_item("qrs_duration", "Durations", "QRS Duration", qrs_dur, "ms", qrs_status, "Median beat QRS onset-to-offset width", 1),
        _make_item("pr_interval", "Intervals", "PR Interval", pr_int, "ms", p_status, "P-onset to QRS-onset on median beat", 1),
        _make_item("qt_interval", "Intervals", "QT Interval", qt_int, "ms", qt_status, "QRS-onset to T-offset on median beat", 1),
        _make_item("qtc_interval", "Intervals", "QTc Interval", qtc_int, "ms", qt_status, qtc_method, 1),
        # Beat features
        _make_item("premature_beat_count", "Beat features", "Premature Beat Count", float(premature_count) if sqi_ok else None, "beats", "reliable" if sqi_ok else "unavailable", f"Beats with RR < 80% of median RR in {window_label}", 0),
        _make_item("qrs_morph_variation", "Beat features", "QRS Morphology Variation", qrs_morph_var, "1-corr", "reliable" if (sqi_ok and len(beats) >= 2) else "unavailable", f"1 - mean Pearson correlation to median beat template in {window_label}", 3),
        # Quality
        _make_item("sqi_score", "Quality", "Signal Quality (SQI)", sqi_score if sqi is not None else None, "score", "reliable" if sqi_ok else "uncertain", "Composite SQI (acceptable >= 0.45); checks lead-off, clipping, drift & EMG noise", 2),
    ]

    return {
        "window_label": window_label,
        "units": units,
        "baseline_method": baseline_method,
        "qtc_method": qtc_method,
        "lead_off": lead_off,
        "unreliable_flags": unreliable_flags,
        "beat_count": int(r_peaks.size),
        "wave_markers": wave_markers,
        "abnormal_beat_indices": abnormal_beats,
        "items": items,
        "by_key": {it["key"]: it for it in items},
    }
