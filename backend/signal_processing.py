"""Signal processing bridge ensuring strict parity with offline ML preprocessing."""

from typing import Optional, Tuple

import numpy as np

from ml.config import DEFAULT_PREPROCESSING, PreprocessingConfig
from ml.preprocessing import SQIResult, preprocess_signal, preprocess_window


class SignalProcessor:
    """Applies runtime-parity ECG filtering, resampling, and SQI checks."""

    def __init__(self, config: PreprocessingConfig = DEFAULT_PREPROCESSING) -> None:
        self.config = config

    def update_config(
        self,
        notch_freq_hz: Optional[float] = None,
        apply_notch: Optional[bool] = None,
    ) -> PreprocessingConfig:
        """Update configurable mains filter parameters (50 Hz / 60 Hz)."""
        self.config = PreprocessingConfig(
            target_fs=self.config.target_fs,
            window_seconds=self.config.window_seconds,
            step_seconds=self.config.step_seconds,
            bandpass_low_hz=self.config.bandpass_low_hz,
            bandpass_high_hz=self.config.bandpass_high_hz,
            filter_order=self.config.filter_order,
            notch_freq_hz=float(notch_freq_hz) if notch_freq_hz is not None else self.config.notch_freq_hz,
            notch_q=self.config.notch_q,
            apply_notch=bool(apply_notch) if apply_notch is not None else self.config.apply_notch,
            normalize_mode=self.config.normalize_mode,
            min_sqi_score=self.config.min_sqi_score,
            confidence_threshold=self.config.confidence_threshold,
            confidence_margin_threshold=self.config.confidence_margin_threshold,
            max_normalized_entropy=self.config.max_normalized_entropy,
        )
        return self.config

    def process_full_recording(
        self,
        samples: np.ndarray,
        orig_fs: float,
        invert_polarity: bool = False,
    ) -> np.ndarray:
        return preprocess_signal(
            samples=samples,
            orig_fs=orig_fs,
            config=self.config,
            invert_polarity=invert_polarity,
        )

    def process_window(
        self,
        raw_samples: np.ndarray,
        orig_fs: float,
        lead_off: bool = False,
        raw_adc_values: Optional[np.ndarray] = None,
        invert_polarity: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, SQIResult]:
        return preprocess_window(
            raw_samples=raw_samples,
            orig_fs=orig_fs,
            config=self.config,
            lead_off=lead_off,
            raw_adc_values=raw_adc_values,
            invert_polarity=invert_polarity,
        )
