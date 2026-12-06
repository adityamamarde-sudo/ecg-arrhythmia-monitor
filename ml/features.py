"""Beat detection and domain-grounded feature extraction for single-lead ECG windows.

Shared between offline training and live ESP32/AD8232 inference to guarantee
feature parity. Designed for 5-second normalized ECG windows at 250 Hz.
"""

from typing import Dict, List, Tuple

import numpy as np
from scipy import signal as sp_signal

FEATURE_NAMES: List[str] = [
    # Heart rate & RR dynamics
    "beat_count",
    "hr_bpm",
    "rr_mean_ms",
    "rr_median_ms",
    "rr_std_ms",
    "rr_cv",
    "rmssd_ms",
    "pnn20",
    "pnn50",
    "rr_min_ratio",
    "rr_max_ratio",
    "rr_iqr_ms",
    "poincare_sd1_ms",
    "poincare_sd2_ms",
    "poincare_sd1_sd2_ratio",
    # Beat morphology & template consistency
    "r_amp_mean",
    "r_amp_std",
    "r_amp_cv",
    "qrs_width_mean_ms",
    "qrs_width_std_ms",
    "qrs_width_max_ms",
    "template_corr_mean",
    "template_corr_min",
    "template_rmse_max",
    "beat_polarity_asymmetry",
    # Spectral & fibrillatory activity
    "spec_power_lf_05_4",
    "spec_power_qrs_4_15",
    "spec_power_hf_15_40",
    "spec_power_fib_4_9",
    "spec_power_qrs_5_20",
    "spec_power_emg_25_40",
    "tq_baseline_fib_ratio",
    "spectral_entropy",
    "dominant_freq_hz",
    # Statistical & Hjorth complexity
    "win_rms",
    "win_std",
    "win_ptp",
    "win_skewness",
    "win_kurtosis",
    "hjorth_mobility",
    "hjorth_complexity",
    "zero_crossing_rate",
    "r_amp_max_median_ratio",
    "beat_outlier_fraction",
]


def detect_r_peaks(normalized_window: np.ndarray, fs: float = 250.0) -> np.ndarray:
    """Detect R-peak sample indices in a bandpass-filtered/normalized single-lead ECG window.

    Uses a Pan-Tompkins-inspired derivative + squaring + moving-window energy
    envelope, followed by local absolute-amplitude refinement so both upright
    and inverted leads (common in AD8232/Challenge2017) are handled uniformly.
    """
    sig = np.asarray(normalized_window, dtype=np.float64)
    n = sig.size
    if n < int(fs * 0.5):
        return np.array([], dtype=np.int64)

    # Smooth slightly and compute derivative energy
    nyq = 0.5 * fs
    b, a = sp_signal.butter(2, [min(5.0 / nyq, 0.9), min(22.0 / nyq, 0.95)], btype="bandpass")
    qrs_band = sp_signal.filtfilt(b, a, sig) if n > 18 else sig

    diff = np.diff(qrs_band, prepend=qrs_band[0])
    squared = diff * diff
    win_len = max(3, int(round(0.11 * fs)))
    kernel = np.ones(win_len, dtype=np.float64) / float(win_len)
    mwi = np.convolve(squared, kernel, mode="same")

    # Adaptive robust threshold using median and 95th percentile
    med = float(np.median(mwi))
    p95 = float(np.percentile(mwi, 95))
    thresh = med + 0.18 * max(p95 - med, 1e-6)

    min_dist = max(1, int(round(0.24 * fs)))  # up to ~250 bpm physiological refractory
    cand_peaks, _ = sp_signal.find_peaks(mwi, height=thresh, distance=min_dist, prominence=0.08 * max(p95, 1e-6))

    if cand_peaks.size == 0:
        return np.array([], dtype=np.int64)

    # Refine each candidate to nearest dominant extremum in the filtered signal
    search_rad = max(2, int(round(0.06 * fs)))
    refined: List[int] = []
    for p in cand_peaks:
        lo = max(0, int(p) - search_rad)
        hi = min(n, int(p) + search_rad + 1)
        seg = np.abs(sig[lo:hi])
        if seg.size == 0:
            continue
        best = lo + int(np.argmax(seg))
        if not refined or (best - refined[-1]) >= min_dist:
            refined.append(best)
        elif abs(sig[best]) > abs(sig[refined[-1]]):
            refined[-1] = best

    return np.asarray(refined, dtype=np.int64)


def _estimate_qrs_width_ms(sig: np.ndarray, r_idx: int, fs: float) -> float:
    """Estimate QRS complex width around an R-peak via half-height crossings."""
    half_search = int(round(0.12 * fs))
    lo = max(0, r_idx - half_search)
    hi = min(sig.size, r_idx + half_search + 1)
    seg = np.abs(sig[lo:hi])
    if seg.size < 5:
        return 80.0
    rel_r = r_idx - lo
    peak_val = float(seg[rel_r])
    if peak_val < 1e-6:
        return 80.0
    half_h = 0.28 * peak_val

    left = rel_r
    while left > 0 and seg[left] > half_h:
        left -= 1
    right = rel_r
    while right < seg.size - 1 and seg[right] > half_h:
        right += 1
    return float((right - left) * 1000.0 / fs)


def _safe_skew_kurt(arr: np.ndarray) -> Tuple[float, float]:
    if arr.size < 4:
        return 0.0, 0.0
    mu = float(np.mean(arr))
    centered = arr - mu
    var = float(np.mean(centered ** 2))
    if var < 1e-12:
        return 0.0, 0.0
    std = np.sqrt(var)
    skew = float(np.mean((centered / std) ** 3))
    kurt = float(np.mean((centered / std) ** 4) - 3.0)
    return float(np.clip(skew, -15.0, 15.0)), float(np.clip(kurt, -10.0, 50.0))


def extract_window_features(
    normalized_window: np.ndarray,
    fs: float = 250.0,
) -> Dict[str, float]:
    """Extract a fixed-order dictionary of ECG features from a normalized window."""
    sig = np.nan_to_num(np.asarray(normalized_window, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = sig.size
    r_peaks = detect_r_peaks(sig, fs=fs)
    beat_count = float(r_peaks.size)

    # RR-interval features
    if r_peaks.size >= 2:
        rr_ms = np.diff(r_peaks) * (1000.0 / fs)
        rr_mean = float(np.mean(rr_ms))
        rr_median = float(np.median(rr_ms))
        rr_std = float(np.std(rr_ms))
        rr_cv = rr_std / max(rr_mean, 1e-6)
        hr_bpm = 60000.0 / max(rr_median, 150.0)
        diffs = np.diff(rr_ms) if rr_ms.size >= 2 else np.array([0.0])
        rmssd = float(np.sqrt(np.mean(diffs ** 2)))
        pnn20 = float(np.mean(np.abs(diffs) > 20.0)) if rr_ms.size >= 2 else 0.0
        pnn50 = float(np.mean(np.abs(diffs) > 50.0)) if rr_ms.size >= 2 else 0.0
        rr_min_ratio = float(np.min(rr_ms)) / max(rr_median, 1e-6)
        rr_max_ratio = float(np.max(rr_ms)) / max(rr_median, 1e-6)
        q75, q25 = np.percentile(rr_ms, [75.0, 25.0])
        rr_iqr = float(q75 - q25)
        sd1 = float(np.std(diffs) / np.sqrt(2.0)) if rr_ms.size >= 2 else 0.0
        sd2_sq = max(0.0, 2.0 * (rr_std ** 2) - 0.5 * (float(np.std(diffs)) ** 2)) if rr_ms.size >= 2 else (rr_std ** 2)
        sd2 = float(np.sqrt(sd2_sq))
        sd1_sd2 = sd1 / max(sd2, 1e-6)
    else:
        rr_mean = rr_median = 0.0
        rr_std = rr_cv = rmssd = pnn20 = pnn50 = 0.0
        rr_min_ratio = rr_max_ratio = 1.0
        rr_iqr = sd1 = sd2 = sd1_sd2 = 0.0
        hr_bpm = 0.0

    # Beat morphology & template correlation
    pre = int(round(0.20 * fs))
    post = int(round(0.32 * fs))
    beat_waves: List[np.ndarray] = []
    r_amps: List[float] = []
    qrs_widths: List[float] = []
    polarity_ratios: List[float] = []

    for r in r_peaks:
        r_amps.append(float(abs(sig[r])))
        qrs_widths.append(_estimate_qrs_width_ms(sig, int(r), fs))
        if r - pre >= 0 and r + post <= n:
            seg = sig[r - pre : r + post]
            beat_waves.append(seg)
            pos_max = float(np.max(seg))
            neg_min = float(abs(np.min(seg)))
            polarity_ratios.append((pos_max - neg_min) / max(pos_max + neg_min, 1e-6))

    if r_amps:
        r_amp_mean = float(np.mean(r_amps))
        r_amp_std = float(np.std(r_amps))
        r_amp_cv = r_amp_std / max(r_amp_mean, 1e-6)
        r_amp_max_med = float(np.max(r_amps)) / max(float(np.median(r_amps)), 1e-6)
        qrs_width_mean = float(np.mean(qrs_widths))
        qrs_width_std = float(np.std(qrs_widths))
        qrs_width_max = float(np.max(qrs_widths))
    else:
        r_amp_mean = r_amp_std = r_amp_cv = r_amp_max_med = 0.0
        qrs_width_mean = qrs_width_std = qrs_width_max = 0.0

    beat_pol_asym = float(np.mean(polarity_ratios)) if polarity_ratios else 0.0

    if len(beat_waves) >= 2:
        mat = np.vstack(beat_waves)
        # Align polarity to median beat template
        template = np.median(mat, axis=0)
        t_norm = np.linalg.norm(template)
        corrs: List[float] = []
        rmses: List[float] = []
        for bw in mat:
            b_norm = np.linalg.norm(bw)
            if t_norm > 1e-6 and b_norm > 1e-6:
                c = float(np.dot(bw, template) / (b_norm * t_norm))
            else:
                c = 0.0
            corrs.append(c)
            rmses.append(float(np.sqrt(np.mean((bw - template) ** 2))))
        template_corr_mean = float(np.mean(corrs))
        template_corr_min = float(np.min(corrs))
        template_rmse_max = float(np.max(rmses))
        beat_outlier_frac = float(np.mean(np.asarray(corrs) < 0.70))
    elif len(beat_waves) == 1:
        template_corr_mean = template_corr_min = 1.0
        template_rmse_max = 0.0
        beat_outlier_frac = 0.0
    else:
        template_corr_mean = template_corr_min = 0.0
        template_rmse_max = 0.0
        beat_outlier_frac = 0.0

    # TQ-segment fibrillatory baseline activity (between QRS complexes)
    qrs_mask = np.zeros(n, dtype=bool)
    qrs_half = int(round(0.09 * fs))
    for r in r_peaks:
        qrs_mask[max(0, r - qrs_half) : min(n, r + qrs_half + 1)] = True
    baseline_samples = sig[~qrs_mask]
    if baseline_samples.size >= 32:
        tq_rms = float(np.sqrt(np.mean(baseline_samples ** 2)))
        qrs_rms = float(np.sqrt(np.mean(sig[qrs_mask] ** 2))) if np.any(qrs_mask) else 1.0
        tq_baseline_fib_ratio = tq_rms / max(qrs_rms, 1e-6)
    else:
        tq_baseline_fib_ratio = 0.0

    # Spectral features
    nperseg = min(n, max(64, int(fs * 2)))
    freqs, psd = sp_signal.welch(sig, fs=fs, nperseg=nperseg)
    trap = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
    total_pow = max(float(trap(psd, freqs)), 1e-12)

    def _band_ratio(f_lo: float, f_hi: float) -> float:
        m = (freqs >= f_lo) & (freqs < f_hi)
        if not np.any(m):
            return 0.0
        return float(trap(psd[m], freqs[m])) / total_pow

    spec_lf = _band_ratio(0.5, 4.0)
    spec_qrs = _band_ratio(4.0, 15.0)
    spec_hf = _band_ratio(15.0, 40.5)
    spec_fib = _band_ratio(4.0, 9.0)
    spec_qrs_5_20 = _band_ratio(5.0, 20.0)
    spec_emg_25_40 = _band_ratio(25.0, 40.5)

    psd_prob = psd / max(float(np.sum(psd)), 1e-12)
    psd_prob = np.clip(psd_prob, 1e-12, 1.0)
    spec_ent = float(-np.sum(psd_prob * np.log2(psd_prob)) / max(np.log2(psd_prob.size), 1.0))
    dom_freq = float(freqs[int(np.argmax(psd))]) if freqs.size else 0.0

    # Statistical & Hjorth parameters
    win_rms = float(np.sqrt(np.mean(sig ** 2))) if n else 0.0
    win_std = float(np.std(sig)) if n else 0.0
    win_ptp = float(np.ptp(sig)) if n else 0.0
    skew, kurt = _safe_skew_kurt(sig)

    d1 = np.diff(sig)
    d2 = np.diff(d1)
    var0 = float(np.var(sig)) if n else 0.0
    var1 = float(np.var(d1)) if d1.size else 0.0
    var2 = float(np.var(d2)) if d2.size else 0.0
    hj_mob = float(np.sqrt(var1 / max(var0, 1e-12)))
    hj_mob_d1 = float(np.sqrt(var2 / max(var1, 1e-12)))
    hj_comp = float(hj_mob_d1 / max(hj_mob, 1e-12))

    zcr = float(np.mean(np.diff(np.signbit(sig)))) if n > 1 else 0.0

    feats = {
        "beat_count": beat_count,
        "hr_bpm": hr_bpm,
        "rr_mean_ms": rr_mean,
        "rr_median_ms": rr_median,
        "rr_std_ms": rr_std,
        "rr_cv": rr_cv,
        "rmssd_ms": rmssd,
        "pnn20": pnn20,
        "pnn50": pnn50,
        "rr_min_ratio": rr_min_ratio,
        "rr_max_ratio": rr_max_ratio,
        "rr_iqr_ms": rr_iqr,
        "poincare_sd1_ms": sd1,
        "poincare_sd2_ms": sd2,
        "poincare_sd1_sd2_ratio": sd1_sd2,
        "r_amp_mean": r_amp_mean,
        "r_amp_std": r_amp_std,
        "r_amp_cv": r_amp_cv,
        "qrs_width_mean_ms": qrs_width_mean,
        "qrs_width_std_ms": qrs_width_std,
        "qrs_width_max_ms": qrs_width_max,
        "template_corr_mean": template_corr_mean,
        "template_corr_min": template_corr_min,
        "template_rmse_max": template_rmse_max,
        "beat_polarity_asymmetry": beat_pol_asym,
        "spec_power_lf_05_4": spec_lf,
        "spec_power_qrs_4_15": spec_qrs,
        "spec_power_hf_15_40": spec_hf,
        "spec_power_fib_4_9": spec_fib,
        "spec_power_qrs_5_20": spec_qrs_5_20,
        "spec_power_emg_25_40": spec_emg_25_40,
        "tq_baseline_fib_ratio": tq_baseline_fib_ratio,
        "spectral_entropy": spec_ent,
        "dominant_freq_hz": dom_freq,
        "win_rms": win_rms,
        "win_std": win_std,
        "win_ptp": win_ptp,
        "win_skewness": skew,
        "win_kurtosis": kurt,
        "hjorth_mobility": hj_mob,
        "hjorth_complexity": hj_comp,
        "zero_crossing_rate": zcr,
        "r_amp_max_median_ratio": r_amp_max_med,
        "beat_outlier_fraction": beat_outlier_frac,
    }
    return {name: float(np.nan_to_num(feats[name], nan=0.0, posinf=0.0, neginf=0.0)) for name in FEATURE_NAMES}


def features_dict_to_vector(feat_dict: Dict[str, float]) -> np.ndarray:
    """Convert feature dict to fixed-order 1D float64 vector matching ``FEATURE_NAMES``."""
    return np.asarray([float(feat_dict.get(k, 0.0)) for k in FEATURE_NAMES], dtype=np.float64)
