"""R-peak detection, beat segmentation, and heart-rate estimation."""

from typing import Any, Dict, List

import numpy as np

from ml.features import detect_r_peaks
from ml.preprocessing import normalize_window


class BeatDetector:
    """Detects QRS/R-peaks and computes instantaneous heart rate from filtered ECG."""

    def detect(self, filtered_or_normalized: np.ndarray, fs: float = 250.0) -> Dict[str, Any]:
        norm = normalize_window(filtered_or_normalized)
        peaks = detect_r_peaks(norm, fs=fs)
        if peaks.size >= 2:
            rr_ms = np.diff(peaks) * (1000.0 / float(fs))
            median_rr = float(np.median(rr_ms))
            hr_bpm = round(60000.0 / max(median_rr, 150.0), 1)
            rr_list = [round(float(x), 1) for x in rr_ms]
        else:
            hr_bpm = 0.0
            rr_list = []

        return {
            "r_peaks": [int(p) for p in peaks.tolist()],
            "r_peak_times_sec": [round(float(p) / float(fs), 3) for p in peaks.tolist()],
            "beat_count": int(peaks.size),
            "hr_bpm": hr_bpm,
            "rr_intervals_ms": rr_list,
        }

    def segment_beats(
        self,
        signal: np.ndarray,
        r_peaks: List[int],
        fs: float = 250.0,
        pre_sec: float = 0.20,
        post_sec: float = 0.36,
    ) -> List[List[float]]:
        pre = int(round(pre_sec * fs))
        post = int(round(post_sec * fs))
        segments: List[List[float]] = []
        for r in r_peaks:
            if r - pre >= 0 and r + post <= signal.size:
                segments.append([round(float(v), 4) for v in signal[r - pre : r + post]])
        return segments
