"""Dataset Mode manager for PhysioNet WFDB records and uploaded ECG files."""

from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
import tempfile
from typing import Any, Dict, List, Optional

import numpy as np

from backend.beat_detection import BeatDetector
from backend.model_inference import ModelInferenceEngine
from backend.signal_processing import SignalProcessor
from ml.config import AD8232_DATA_DIR, DATA_DIR, STAGE1_DISPLAY_NAMES
from ml.datasets import DATASET_REGISTRY, get_dataset_dir, list_supported_datasets
from ml.hardware_validation import load_ad8232_recording
from ml.preprocessing import preprocess_window
from ml.wfdb_loader import discover_records, load_wfdb_record


class DatasetManager:
    """Loads WFDB or uploaded ECG files, visualizes waveforms, and runs Stage 1/2 analysis."""

    def __init__(
        self,
        signal_processor: SignalProcessor,
        beat_detector: BeatDetector,
        inference_engine: ModelInferenceEngine,
    ) -> None:
        self.signal_processor = signal_processor
        self.beat_detector = beat_detector
        self.inference_engine = inference_engine

    def list_local_catalog(self) -> Dict[str, Any]:
        """List all 6 supported PhysioNet datasets with local record lists + AD8232 captures."""
        catalog: List[Dict[str, Any]] = []
        for spec_info in list_supported_datasets():
            ds_id = str(spec_info["dataset_id"])
            ds_dir = get_dataset_dir(ds_id, DATA_DIR)
            records = discover_records(ds_dir)
            catalog.append({
                **spec_info,
                "downloaded": len(records) > 0,
                "record_count": len(records),
                "records": records,
            })

        ad8232_files = []
        if AD8232_DATA_DIR.exists():
            ad8232_files = sorted(
                p.name
                for p in AD8232_DATA_DIR.iterdir()
                if p.is_file() and p.suffix.lower() in (".csv", ".json", ".hea")
            )

        return {
            "physionet_datasets": catalog,
            "ad8232_recordings": ad8232_files,
        }

    def analyze_physionet_record(
        self,
        dataset_id: str,
        record_name: str,
        duration_sec: float = 30.0,
        start_sec: float = 0.0,
        invert_polarity: bool = False,
    ) -> Dict[str, Any]:
        """Load a slice of a PhysioNet WFDB record, preprocess, detect beats, and run inference."""
        if dataset_id not in DATASET_REGISTRY:
            raise ValueError(f"Unknown dataset '{dataset_id}'")

        # Read full header first to compute slice safely
        full_rec = load_wfdb_record(dataset_id, record_name, data_root=DATA_DIR)
        fs = float(full_rec.fs)
        start_idx = max(0, int(round(start_sec * fs)))
        end_idx = min(full_rec.signal.size, start_idx + int(round(duration_sec * fs)))
        if end_idx <= start_idx:
            raise ValueError("Requested slice is outside recording duration.")

        raw_slice = full_rec.signal[start_idx:end_idx]
        if invert_polarity:
            raw_slice = -raw_slice

        return self._run_analysis_payload(
            source_name=f"{dataset_id}/{record_name}",
            dataset_id=dataset_id,
            channel_name=full_rec.channel_name,
            all_channels=full_rec.all_channels,
            orig_fs=fs,
            total_duration_sec=round(full_rec.signal.size / fs, 2),
            slice_start_sec=round(start_idx / fs, 2),
            raw_slice=raw_slice,
            units=full_rec.units,
            expert_beats=[
                {
                    "time_sec": round((int(s) - start_idx) / fs, 3),
                    "symbol": sym,
                }
                for s, sym in zip(full_rec.beat_samples, full_rec.beat_symbols)
                if start_idx <= s < end_idx
            ],
            expert_rhythms=[
                {
                    "time_sec": round(max(0, int(pos) - start_idx) / fs, 3),
                    "aux_note": tok,
                }
                for pos, tok in full_rec.rhythm_transitions
                if pos < end_idx
            ],
            record_label=full_rec.record_label,
        )

    def analyze_uploaded_bytes(
        self,
        filename: str,
        content: bytes,
        duration_sec: float = 30.0,
        invert_polarity: bool = False,
    ) -> Dict[str, Any]:
        """Analyze an uploaded CSV or JSON ECG recording."""
        suffix = Path(filename).suffix.lower()
        if suffix not in (".csv", ".json"):
            raise ValueError("Uploaded file must be .csv or .json (use local WFDB catalog for .hea/.dat).")

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / Path(filename).name
            tmp_path.write_bytes(content)
            loaded = load_ad8232_recording(tmp_path)

        fs = float(loaded["fs"])
        sig = loaded["signal_mv"]
        max_len = min(sig.size, int(round(duration_sec * fs)))
        raw_slice = sig[:max_len]
        if invert_polarity or loaded.get("invert_polarity"):
            raw_slice = -raw_slice

        return self._run_analysis_payload(
            source_name=f"upload/{Path(filename).name}",
            dataset_id="uploaded_file",
            channel_name=str(loaded["lead_config"]),
            all_channels=[str(loaded["lead_config"])],
            orig_fs=fs,
            total_duration_sec=round(sig.size / fs, 2),
            slice_start_sec=0.0,
            raw_slice=raw_slice,
            units=str(loaded["units"]),
            raw_adc_slice=loaded["raw_adc"][:max_len] if loaded["raw_adc"] is not None else None,
            lead_off_slice=loaded["lead_off"][:max_len],
            expert_beats=[],
            expert_rhythms=[],
            record_label=loaded.get("ground_truth_label"),
        )

    def analyze_ad8232_file(
        self,
        filename: str,
        duration_sec: float = 30.0,
        invert_polarity: bool = False,
    ) -> Dict[str, Any]:
        """Analyze a captured hardware file stored in data/ad8232_recordings/."""
        fpath = AD8232_DATA_DIR / Path(filename).name
        if not fpath.exists():
            raise FileNotFoundError(f"AD8232 recording not found: {fpath}")
        loaded = load_ad8232_recording(fpath)
        fs = float(loaded["fs"])
        sig = loaded["signal_mv"]
        max_len = min(sig.size, int(round(duration_sec * fs)))
        raw_slice = sig[:max_len]
        if invert_polarity or loaded.get("invert_polarity"):
            raw_slice = -raw_slice

        return self._run_analysis_payload(
            source_name=f"ad8232/{fpath.name}",
            dataset_id="ad8232_hardware",
            channel_name=str(loaded["lead_config"]),
            all_channels=[str(loaded["lead_config"])],
            orig_fs=fs,
            total_duration_sec=round(sig.size / fs, 2),
            slice_start_sec=0.0,
            raw_slice=raw_slice,
            units=str(loaded["units"]),
            raw_adc_slice=loaded["raw_adc"][:max_len] if loaded["raw_adc"] is not None else None,
            lead_off_slice=loaded["lead_off"][:max_len],
            expert_beats=[],
            expert_rhythms=[],
            record_label=loaded.get("ground_truth_label"),
        )

    def _run_analysis_payload(
        self,
        source_name: str,
        dataset_id: str,
        channel_name: str,
        all_channels: List[str],
        orig_fs: float,
        total_duration_sec: float,
        slice_start_sec: float,
        raw_slice: np.ndarray,
        units: str,
        expert_beats: List[Dict[str, Any]],
        expert_rhythms: List[Dict[str, Any]],
        record_label: Optional[str] = None,
        raw_adc_slice: Optional[np.ndarray] = None,
        lead_off_slice: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        cfg = self.signal_processor.config
        filtered_250 = self.signal_processor.process_full_recording(raw_slice, orig_fs=orig_fs)
        target_fs = float(cfg.target_fs)

        beats = self.beat_detector.detect(filtered_250, fs=target_fs)

        # Window-by-window inference matching training config
        win_orig = int(round(orig_fs * cfg.window_seconds))
        step_orig = int(round(orig_fs * cfg.step_seconds))
        windows_results: List[Dict[str, Any]] = []
        class_counts: Counter[str] = Counter()

        units_display = "mV (AD8232 est.)" if "adc" in units.lower() else units
        for idx, start in enumerate(range(0, max(0, raw_slice.size - win_orig + 1), max(1, step_orig))):
            end = start + win_orig
            seg = raw_slice[start:end]
            seg_adc = raw_adc_slice[start:end] if raw_adc_slice is not None else None
            seg_lo = bool(np.any(lead_off_slice[start:end])) if lead_off_slice is not None else False
            s_sec = round(start / orig_fs, 2)
            e_sec = round(end / orig_fs, 2)
            filt_win, norm, sqi = preprocess_window(seg, orig_fs=orig_fs, config=cfg, lead_off=seg_lo, raw_adc_values=seg_adc)
            pred = self.inference_engine.predict_window(
                norm,
                sqi=sqi,
                filtered_window=filt_win,
                units=units_display,
                window_label=f"5.0 s ({s_sec}–{e_sec} s)",
                lead_off=seg_lo,
            )
            pred["window_index"] = idx
            pred["start_sec"] = s_sec
            pred["end_sec"] = e_sec
            windows_results.append(pred)
            class_counts[pred["predicted_class"]] += 1

        dominant_class = class_counts.most_common(1)[0][0] if class_counts else "Unclassified – clinical review required"
        rep_win = next((w for w in windows_results if w["predicted_class"] == dominant_class), windows_results[0] if windows_results else None)
        mean_conf = (
            round(float(np.mean([w["confidence"] for w in windows_results])), 4)
            if windows_results
            else 0.0
        )
        mean_sqi = (
            round(float(np.mean([w["sqi"]["score"] for w in windows_results])), 4)
            if windows_results
            else 0.0
        )

        # Full-slice PQRST measurements for the main waveform panel
        from ml.measurements import extract_ecg_measurements
        from ml.preprocessing import compute_sqi
        full_sqi = compute_sqi(raw_slice, filtered_250, fs=target_fs, lead_off=bool(np.any(lead_off_slice)) if lead_off_slice is not None else False)
        full_measurements = extract_ecg_measurements(
            filtered_signal=filtered_250,
            fs=target_fs,
            sqi=full_sqi,
            units=units_display,
            window_label=f"{round(raw_slice.size / orig_fs, 1)} s recording slice",
        )

        # Downsample raw trace to target_fs for clean frontend overlay comparison
        raw_t = np.linspace(0.0, raw_slice.size / orig_fs, num=raw_slice.size, endpoint=False)
        filt_t = np.linspace(0.0, filtered_250.size / target_fs, num=filtered_250.size, endpoint=False)

        return {
            "analyzed_at_utc": datetime.now(timezone.utc).isoformat(),
            "metadata": {
                "source_name": source_name,
                "dataset_id": dataset_id,
                "selected_channel": channel_name,
                "all_channels": all_channels,
                "orig_fs_hz": orig_fs,
                "target_fs_hz": target_fs,
                "units": units_display,
                "filter_settings": (
                    f"Bandpass {cfg.bandpass_low_hz}–{cfg.bandpass_high_hz} Hz (order {cfg.filter_order})"
                    + (f" + Notch {cfg.notch_freq_hz} Hz" if cfg.apply_notch else "")
                ),
                "preprocessing_version": "parity_v1",
                "total_duration_sec": total_duration_sec,
                "slice_start_sec": slice_start_sec,
                "analyzed_duration_sec": round(raw_slice.size / orig_fs, 2),
                "record_label": record_label,
            },
            "waveform": {
                "raw_times_sec": [round(float(x), 4) for x in raw_t.tolist()],
                "raw_values": [round(float(x), 5) for x in raw_slice.tolist()],
                "filtered_times_sec": [round(float(x), 4) for x in filt_t.tolist()],
                "filtered_values": [round(float(x), 5) for x in filtered_250.tolist()],
            },
            "beats": beats,
            "measurements": full_measurements,
            "expert_annotations": {
                "beats": expert_beats,
                "rhythms": expert_rhythms,
            },
            "summary": {
                "model_loaded": self.inference_engine.is_loaded,
                "model_version": self.inference_engine.model_version,
                "windows_analyzed": len(windows_results),
                "dominant_class": dominant_class,
                "dominant_display_name": (
                    rep_win["display_name"]
                    if rep_win is not None
                    else STAGE1_DISPLAY_NAMES.get(dominant_class, dominant_class)
                ),
                "mean_confidence": mean_conf,
                "mean_sqi": mean_sqi,
                "class_counts": dict(class_counts),
                "representative_window": rep_win,
                "limitations": [
                    "Educational/research screening prototype — not a medical diagnostic device.",
                    "Single-lead analysis cannot diagnose myocardial infarction or replace 12-lead clinical ECG.",
                ],
            },
            "windows": windows_results,
        }
