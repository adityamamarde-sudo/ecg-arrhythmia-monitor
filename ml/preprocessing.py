"""Shared ECG preprocessing, resampling, AD8232 conversion, and Signal Quality Index (SQI).

This module is imported by BOTH offline training (``ml/``) and live/dataset inference
(``backend/``) so preprocessing parameters, filter order, resampling, and quality gates
remain strictly identical between training and deployment.
"""

from dataclasses import asdict, dataclass
from fractions import Fraction
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy import signal as sp_signal

from ml.config import DEFAULT_PREPROCESSING, PreprocessingConfig


@dataclass
class SQIResult:
    """Signal quality assessment for a single ECG analysis window."""

    score: float
    is_acceptable: bool
    reasons: List[str]
    metrics: Dict[str, float]

    def to_dict(self) -> dict:
        return asdict(self)


def ad8232_adc_to_mv(
    adc_values: Sequence[float] | np.ndarray,
    vref: float = 3.3,
    adc_max: int = 4095,
    total_gain: float = 1100.0,
) -> np.ndarray:
    """Convert raw ESP32 12-bit ADC counts from an AD8232 module to approximate millivolts.

    AD8232 uses a 1.5 V / Vref/2 virtual ground and typical instrumentation+opamp
    gain of 1100 V/V (100x INA * 11x output stage). Converting to approximate mV
    keeps physical scale consistent with PhysioNet WFDB recordings before robust z-scoring.
    """
    arr = np.asarray(adc_values, dtype=np.float64)
    volts = (arr / float(adc_max)) * float(vref)
    centered_volts = volts - (float(vref) / 2.0)
    millivolts = (centered_volts / float(total_gain)) * 1000.0
    return millivolts


def resample_signal(
    samples: Sequence[float] | np.ndarray,
    orig_fs: float,
    target_fs: float,
) -> np.ndarray:
    """Resample a 1D ECG signal from ``orig_fs`` to ``target_fs`` using polyphase filtering."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    if orig_fs <= 0 or target_fs <= 0:
        raise ValueError(f"Sampling frequencies must be positive (got orig_fs={orig_fs}, target_fs={target_fs})")
    if abs(orig_fs - target_fs) < 1e-6:
        return arr.copy()

    ratio = Fraction(float(target_fs) / float(orig_fs)).limit_denominator(100)
    resampled = sp_signal.resample_poly(arr, ratio.numerator, ratio.denominator)
    expected_len = max(1, int(round(arr.size * float(target_fs) / float(orig_fs))))
    if resampled.size > expected_len:
        resampled = resampled[:expected_len]
    elif resampled.size < expected_len:
        pad = np.full(expected_len - resampled.size, resampled[-1], dtype=np.float64)
        resampled = np.concatenate([resampled, pad])
    return resampled


def bandpass_filter(
    samples: np.ndarray,
    fs: float,
    low_hz: float = 0.5,
    high_hz: float = 40.0,
    order: int = 4,
) -> np.ndarray:
    """Apply zero-phase Butterworth bandpass filtering to suppress baseline wander and EMG noise."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size < 16:
        return arr - np.median(arr) if arr.size else arr.copy()

    nyquist = 0.5 * fs
    low = max(low_hz / nyquist, 1e-4)
    high = min(high_hz / nyquist, 0.99)
    if low >= high:
        return arr - np.median(arr)

    sos = sp_signal.butter(order, [low, high], btype="bandpass", output="sos")
    # Check minimum length required by sosfiltfilt (default padlen = 3 * (2 * n_sections + 1 - min(...)))
    min_len = 3 * (sos.shape[0] * 2 + 1)
    if arr.size <= min_len:
        return sp_signal.sosfilt(sos, arr - np.median(arr))
    return sp_signal.sosfiltfilt(sos, arr)


def notch_filter(
    samples: np.ndarray,
    fs: float,
    freq_hz: float = 50.0,
    q: float = 30.0,
) -> np.ndarray:
    """Apply zero-phase IIR notch filter for 50 Hz or 60 Hz mains powerline interference."""
    arr = np.asarray(samples, dtype=np.float64)
    if arr.size < 16 or freq_hz <= 0 or freq_hz >= 0.5 * fs:
        return arr.copy()

    b, a = sp_signal.iirnotch(w0=freq_hz, Q=q, fs=fs)
    min_len = 3 * max(len(a), len(b))
    if arr.size <= min_len:
        return sp_signal.lfilter(b, a, arr)
    return sp_signal.filtfilt(b, a, arr)


def normalize_window(window: np.ndarray, mode: str = "robust_zscore") -> np.ndarray:
    """Normalize a filtered ECG window for cross-device / cross-dataset amplitude parity."""
    arr = np.asarray(window, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()

    if mode == "robust_zscore":
        med = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75.0, 25.0])
        iqr = float(q75 - q25)
        scale = iqr / 1.349 if iqr > 1e-6 else float(np.std(arr))
        if scale < 1e-6:
            return np.zeros_like(arr)
        normalized = (arr - med) / scale
        return np.clip(normalized, -15.0, 15.0)
    elif mode == "zscore":
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < 1e-6:
            return np.zeros_like(arr)
        return np.clip((arr - mean) / std, -15.0, 15.0)
    else:
        raise ValueError(f"Unsupported normalize_mode: {mode}")


def compute_sqi(
    raw_window: np.ndarray,
    filtered_window: np.ndarray,
    fs: float,
    lead_off: bool = False,
    min_sqi_score: float = DEFAULT_PREPROCESSING.min_sqi_score,
    raw_adc_values: Optional[np.ndarray] = None,
    adc_max: int = 4095,
) -> SQIResult:
    """Compute a deterministic Signal Quality Index (SQI) in [0, 1] for an ECG window.

    Detects:
    - Hardware lead-off status (AD8232 LO+ / LO-)
    - NaN/Inf values
    - Flatline / disconnected sensor
    - ADC rail saturation / clipping
    - Excessive baseline drift
    - Excessive high-frequency muscle/motion artifact relative to QRS energy (5-20 Hz)
    """
    reasons: List[str] = []
    raw = np.asarray(raw_window, dtype=np.float64)
    filt = np.asarray(filtered_window, dtype=np.float64)

    if lead_off:
        return SQIResult(
            score=0.0,
            is_acceptable=False,
            reasons=["AD8232 lead-off detected (LO+/LO- active)"],
            metrics={"flatline": 1.0, "saturation_ratio": 0.0, "qrs_band_ratio": 0.0},
        )

    if raw.size < int(fs * 1.5) or not np.all(np.isfinite(raw)) or not np.all(np.isfinite(filt)):
        return SQIResult(
            score=0.0,
            is_acceptable=False,
            reasons=["Window contains non-finite samples or insufficient length"],
            metrics={"finite": 0.0},
        )

    raw_std = float(np.std(raw))
    filt_std = float(np.std(filt))
    filt_ptp = float(np.ptp(filt))

    if filt_std < 1e-4 or filt_ptp < 5e-4:
        return SQIResult(
            score=0.05,
            is_acceptable=False,
            reasons=["Flatline or near-zero signal amplitude"],
            metrics={"filt_std": filt_std, "filt_ptp": filt_ptp},
        )

    score = 1.0

    # Check saturation / rail clipping
    saturation_ratio = 0.0
    if raw_adc_values is not None and raw_adc_values.size == raw.size:
        adc = np.asarray(raw_adc_values, dtype=np.float64)
        sat_mask = (adc <= 5.0) | (adc >= float(adc_max) - 5.0)
        saturation_ratio = float(np.mean(sat_mask))
    else:
        # Generic clipping check: repeated extreme boundary values
        hi = float(np.max(raw))
        lo = float(np.min(raw))
        span = hi - lo
        if span > 1e-6:
            near_extremes = (raw >= hi - 0.002 * span) | (raw <= lo + 0.002 * span)
            # Only penalize if unusually large fraction sits flat at rails
            diff_zero = np.abs(np.diff(raw, prepend=raw[0])) < 1e-6
            saturation_ratio = float(np.mean(near_extremes & diff_zero))

    if saturation_ratio > 0.05:
        penalty = min(0.65, saturation_ratio * 2.5)
        score -= penalty
        reasons.append(f"Signal rail saturation / clipping ({saturation_ratio:.1%} samples)")

    # Spectral power balance on raw vs filtered
    nperseg = min(raw.size, max(64, int(fs * 2)))
    freqs_f, psd_f = sp_signal.welch(filt, fs=fs, nperseg=nperseg)
    total_f = float(np.trapezoid(psd_f, freqs_f)) if hasattr(np, "trapezoid") else float(np.trapz(psd_f, freqs_f))
    total_f = max(total_f, 1e-12)

    qrs_mask = (freqs_f >= 5.0) & (freqs_f <= 20.0)
    hf_mask = (freqs_f >= 30.0) & (freqs_f <= min(45.0, 0.49 * fs))
    lf_mask = (freqs_f >= 0.5) & (freqs_f < 2.5)

    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    qrs_power = float(trap(psd_f[qrs_mask], freqs_f[qrs_mask])) if np.any(qrs_mask) else 0.0
    hf_power = float(trap(psd_f[hf_mask], freqs_f[hf_mask])) if np.any(hf_mask) else 0.0
    lf_power = float(trap(psd_f[lf_mask], freqs_f[lf_mask])) if np.any(lf_mask) else 0.0

    qrs_ratio = qrs_power / total_f
    hf_ratio = hf_power / total_f
    lf_ratio = lf_power / total_f

    # Check raw baseline wander vs filtered energy
    drift_ratio = raw_std / max(filt_std, 1e-6)
    if drift_ratio > 8.0:
        score -= 0.25
        reasons.append(f"Severe baseline wander (raw/filtered std ratio {drift_ratio:.1f})")

    if qrs_ratio < 0.14:
        score -= 0.30
        reasons.append(f"Low QRS spectral energy ratio ({qrs_ratio:.2f})")

    if hf_ratio > 0.35:
        score -= 0.35
        reasons.append(f"High-frequency EMG/motion noise ({hf_ratio:.2f})")

    # Extreme impulsive spike check (e.g. electrode tap / disconnection transient)
    med_f = float(np.median(filt))
    mad_f = max(float(np.percentile(np.abs(filt - med_f), 75)) * 1.4826, 1e-6)
    abs_norm = np.abs(filt - med_f) / mad_f
    extreme_spike_ratio = float(np.mean(abs_norm > 25.0))
    if extreme_spike_ratio > 0.03:
        score -= 0.25
        reasons.append(f"Impulsive motion artifacts ({extreme_spike_ratio:.1%} extreme samples)")

    # Continuous mid-band oscillation / EMG / aliased hum check (e.g. ~10-25 Hz noise)
    # Normal QRS complexes have sharp high crest ratio; VT has low ZCR (<5 Hz), unlike >=7.5 Hz buzz.
    mad_med = max(float(np.median(np.abs(filt - med_f))) * 1.4826, 1e-6)
    crest_ratio = float(np.percentile(np.abs(filt - med_f), 98)) / mad_med
    zcr_hz = float(np.mean(np.diff(np.signbit(filt - med_f)))) * (float(fs) / 2.0)
    if crest_ratio < 2.6 and zcr_hz >= 7.5:
        score -= 0.60
        reasons.append(
            f"Continuous mid-band baseline interference / EMG ({zcr_hz:.1f} Hz, crest {crest_ratio:.2f})"
        )

    # Plausible QRS rate check (not pure 50/60Hz sinusoid or zero-beat flatline)
    # Count local peaks above 45% of 98th percentile amplitude
    p98 = float(np.percentile(np.abs(filt), 98))
    if p98 > 1e-6:
        min_dist = max(1, int(0.22 * fs))
        peaks, _ = sp_signal.find_peaks(np.abs(filt), height=0.35 * p98, distance=min_dist)
        dur_sec = filt.size / float(fs)
        peak_rate_bpm = (peaks.size / max(dur_sec, 0.5)) * 60.0
        if peak_rate_bpm < 20.0 or peak_rate_bpm > 260.0:
            score -= 0.25
            reasons.append(f"Implausible candidate peak rate ({peak_rate_bpm:.0f} bpm)")
    else:
        peak_rate_bpm = 0.0

    score = float(np.clip(score, 0.0, 1.0))
    is_acceptable = score >= float(min_sqi_score)
    if not is_acceptable and not reasons:
        reasons.append(f"SQI score {score:.2f} below threshold {min_sqi_score:.2f}")

    return SQIResult(
        score=round(score, 4),
        is_acceptable=is_acceptable,
        reasons=reasons,
        metrics={
            "filt_std": round(filt_std, 5),
            "filt_ptp": round(filt_ptp, 5),
            "saturation_ratio": round(saturation_ratio, 4),
            "qrs_band_ratio": round(qrs_ratio, 4),
            "hf_noise_ratio": round(hf_ratio, 4),
            "lf_drift_ratio": round(lf_ratio, 4),
            "drift_ratio": round(drift_ratio, 3),
            "crest_ratio": round(crest_ratio, 2),
            "zcr_hz": round(zcr_hz, 2),
            "candidate_peak_bpm": round(peak_rate_bpm, 1),
        },
    )


def preprocess_signal(
    samples: Sequence[float] | np.ndarray,
    orig_fs: float,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    invert_polarity: bool = False,
) -> np.ndarray:
    """Resample, optionally invert polarity (for reversed lead placement), bandpass, and notch filter."""
    arr = np.asarray(samples, dtype=np.float64)
    if invert_polarity:
        arr = -arr
    arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
    resampled = resample_signal(arr, orig_fs=orig_fs, target_fs=float(config.target_fs))
    filtered = bandpass_filter(
        resampled,
        fs=float(config.target_fs),
        low_hz=config.bandpass_low_hz,
        high_hz=config.bandpass_high_hz,
        order=config.filter_order,
    )
    if config.apply_notch and config.notch_freq_hz > 0:
        filtered = notch_filter(
            filtered,
            fs=float(config.target_fs),
            freq_hz=config.notch_freq_hz,
            q=config.notch_q,
        )
    return filtered


def preprocess_window(
    raw_samples: Sequence[float] | np.ndarray,
    orig_fs: float,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    lead_off: bool = False,
    raw_adc_values: Optional[np.ndarray] = None,
    invert_polarity: bool = False,
) -> Tuple[np.ndarray, np.ndarray, SQIResult]:
    """Run full parity preprocessing on a single ECG window.

    Returns ``(filtered_mv_or_units, normalized_window, sqi_result)``.
    """
    raw_arr = np.asarray(raw_samples, dtype=np.float64)
    if invert_polarity:
        raw_arr = -raw_arr
    resampled_raw = resample_signal(
        np.nan_to_num(raw_arr, nan=0.0, posinf=0.0, neginf=0.0),
        orig_fs=orig_fs,
        target_fs=float(config.target_fs),
    )
    filtered = bandpass_filter(
        resampled_raw,
        fs=float(config.target_fs),
        low_hz=config.bandpass_low_hz,
        high_hz=config.bandpass_high_hz,
        order=config.filter_order,
    )
    if config.apply_notch and config.notch_freq_hz > 0:
        filtered = notch_filter(
            filtered,
            fs=float(config.target_fs),
            freq_hz=config.notch_freq_hz,
            q=config.notch_q,
        )

    sqi = compute_sqi(
        raw_window=resampled_raw,
        filtered_window=filtered,
        fs=float(config.target_fs),
        lead_off=lead_off,
        min_sqi_score=config.min_sqi_score,
        raw_adc_values=raw_adc_values,
    )
    normalized = normalize_window(filtered, mode=config.normalize_mode)
    return filtered, normalized, sqi
