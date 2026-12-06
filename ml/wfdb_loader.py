"""WFDB recording and annotation reader with strict label provenance.

Reads WFDB signals and annotations across MITDB, AFDB, CinC Challenge 2017,
VFDB, SVDB, and NSRDB without inventing missing labels or misrepresenting
rhythm vs. beat-level annotations.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple
import csv

import numpy as np
import wfdb

from ml.config import PREFERRED_SINGLE_LEAD_CHANNELS, PreprocessingConfig, DEFAULT_PREPROCESSING
from ml.datasets import DATASET_REGISTRY, get_dataset_dir, resolve_subject_id
from ml.preprocessing import preprocess_window

NORMAL_BEAT_SYMBOLS = {"N", "L", "R", "e", "j"}
SV_ECTOPIC_SYMBOLS = {"A", "a", "J", "S"}
PVC_BEAT_SYMBOLS = {"V", "E"}
OTHER_BEAT_SYMBOLS = {"F", "/", "f", "Q"}
NOISE_MARKERS = {"~"}

RHYTHM_TO_STAGE1: Dict[str, str] = {
    "(N": "normal_rhythm",
    "(NSR": "normal_rhythm",
    "(AFIB": "atrial_fibrillation",
    "(AF": "atrial_fibrillation",
    "(AFL": "other_abnormal",
    "(VT": "other_abnormal",
    "(VF": "other_abnormal",
    "(VFIB": "other_abnormal",
    "(VFL": "other_abnormal",
    "(SVTA": "other_abnormal",
    "(NOD": "other_abnormal",
    "(J": "other_abnormal",
    "(IVR": "other_abnormal",
    "(PREX": "other_abnormal",
    "(P": "other_abnormal",
    "(PM": "other_abnormal",
    "(B": "other_abnormal",
    "(SBR": "other_abnormal",
    "(T": "other_abnormal",
    "(BI": "other_abnormal",
    "(TRIG": "other_abnormal",
    "(AB": "other_abnormal",
    "(VER": "other_abnormal",
    "(HGEA": "other_abnormal",
    "(ASYS": "other_abnormal",
    "(NOISE": "noisy_signal",
}

RHYTHM_TO_STAGE2: Dict[str, str] = {
    "(AFL": "atrial_flutter",
    "(VT": "ventricular_tachycardia",
    "(VF": "ventricular_fibrillation",
    "(VFIB": "ventricular_fibrillation",
    "(VFL": "ventricular_fibrillation",
    "(B": "bradycardia_tachycardia",
    "(SBR": "bradycardia_tachycardia",
    "(T": "bradycardia_tachycardia",
}

CHALLENGE2017_TO_STAGE1: Dict[str, str] = {
    "N": "normal_rhythm",
    "A": "atrial_fibrillation",
    "O": "other_abnormal",
    "~": "noisy_signal",
}


@dataclass
class LoadedWFDBRecord:
    """Single-lead ECG signal and verified annotation payload from a WFDB record."""

    dataset_id: str
    record_name: str
    subject_id: str
    fs: float
    channel_index: int
    channel_name: str
    all_channels: List[str]
    units: str
    signal: np.ndarray
    beat_samples: np.ndarray
    beat_symbols: List[str]
    rhythm_transitions: List[Tuple[int, str]]
    noise_samples: List[int]
    annotation_extension: Optional[str]
    record_label: Optional[str] = None
    comments: List[str] = field(default_factory=list)


def select_single_lead_channel(
    sig_names: Sequence[str],
    preferred: Sequence[str] = PREFERRED_SINGLE_LEAD_CHANNELS,
) -> Tuple[int, str, str]:
    """Select the single ECG channel most compatible with a bipolar limb lead."""
    names = [str(s).strip() for s in sig_names]
    if not names:
        return 0, "CH0", "No channel names in header; defaulted to channel 0."

    upper_map = {name.upper(): idx for idx, name in enumerate(names)}
    for pref in preferred:
        if pref.upper() in upper_map:
            idx = upper_map[pref.upper()]
            return idx, names[idx], f"Selected preferred single-lead channel '{names[idx]}' from {names}."

    return 0, names[0], f"Preferred channel not found; selected channel 0 ('{names[0]}') from {names}."


def load_challenge2017_references(dataset_dir: Path) -> Dict[str, str]:
    """Load Challenge 2017 reference labels from REFERENCE*.csv if present."""
    refs: Dict[str, str] = {}
    for candidate in ("REFERENCE-v3.csv", "REFERENCE.csv", "REFERENCE-original.csv"):
        csv_path = dataset_dir / candidate
        if csv_path.exists():
            with csv_path.open("r", encoding="utf-8", newline="") as f:
                reader = csv.reader(f)
                for row in reader:
                    if len(row) >= 2:
                        rec, lbl = row[0].strip(), row[1].strip()
                        rec_stem = Path(rec).name
                        if rec_stem and lbl in CHALLENGE2017_TO_STAGE1:
                            refs[rec_stem] = lbl
            if refs:
                return refs
    return refs


def _clean_aux_note(note: str) -> str:
    """Normalize WFDB aux_note rhythm strings (strip null bytes and whitespace)."""
    if not note:
        return ""
    cleaned = note.replace("\x00", "").strip()
    if not cleaned:
        return ""
    # Take the primary rhythm token (e.g. "(AFIB" from "(AFIB\x00")
    token = cleaned.split()[0]
    return token


def _find_record_base(dataset_dir: Path, record_name: str) -> Path:
    """Locate the WFDB record path (without extension) inside ``dataset_dir``."""
    direct = dataset_dir / record_name
    if direct.with_suffix(".hea").exists():
        return direct
    for hea_path in dataset_dir.rglob(f"{Path(record_name).name}.hea"):
        return hea_path.with_suffix("")
    raise FileNotFoundError(f"WFDB header for record '{record_name}' not found under {dataset_dir}")


def discover_records(dataset_dir: Path) -> List[str]:
    """Discover all WFDB record names relative to ``dataset_dir``."""
    if not dataset_dir.exists():
        return []
    records: List[str] = []
    for hea in sorted(dataset_dir.rglob("*.hea")):
        rel = hea.relative_to(dataset_dir).with_suffix("")
        records.append(rel.as_posix())
    return records


def load_wfdb_record(
    dataset_id: str,
    record_name: str,
    data_root: Optional[Path] = None,
    max_samples: Optional[int] = None,
    channel_index: Optional[int] = None,
) -> LoadedWFDBRecord:
    """Read a WFDB record and its verified annotations without altering label semantics."""
    dataset_dir = get_dataset_dir(dataset_id, data_root) if data_root else get_dataset_dir(dataset_id)
    record_base = _find_record_base(dataset_dir, record_name)

    header = wfdb.rdheader(str(record_base))
    sig_names = list(header.sig_name or [])
    if channel_index is not None and 0 <= channel_index < len(sig_names):
        ch_idx = channel_index
        ch_name = sig_names[ch_idx]
    else:
        ch_idx, ch_name, _ = select_single_lead_channel(sig_names)

    samp_to = min(int(header.sig_len), int(max_samples)) if max_samples else None
    rec = wfdb.rdrecord(str(record_base), channels=[ch_idx], sampto=samp_to)
    sig = np.asarray(rec.p_signal[:, 0], dtype=np.float64)
    sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
    units = (rec.units[0] if rec.units else "mV") or "mV"

    spec = DATASET_REGISTRY[dataset_id]
    ann_ext: Optional[str] = None
    beat_samples: List[int] = []
    beat_symbols: List[str] = []
    rhythm_transitions: List[Tuple[int, str]] = []
    noise_samples: List[int] = []

    for ext in spec.annotation_extensions:
        ann_file = record_base.with_suffix(f".{ext}")
        if ann_file.exists():
            try:
                ann = wfdb.rdann(str(record_base), ext, sampto=samp_to)
                ann_ext = ext
                aux_notes = ann.aux_note if ann.aux_note is not None else [""] * len(ann.sample)
                for samp, sym, aux in zip(ann.sample, ann.symbol, aux_notes):
                    s_int = int(samp)
                    sym_str = str(sym).strip()
                    aux_tok = _clean_aux_note(str(aux))
                    if aux_tok.startswith("(") and aux_tok in RHYTHM_TO_STAGE1:
                        rhythm_transitions.append((s_int, aux_tok))
                    elif aux_tok.startswith("(") and sym_str == "+":
                        # Preserve unknown rhythm markers transparently too
                        rhythm_transitions.append((s_int, aux_tok))
                    if sym_str in NOISE_MARKERS or aux_tok == "(NOISE":
                        noise_samples.append(s_int)
                    if sym_str in (NORMAL_BEAT_SYMBOLS | SV_ECTOPIC_SYMBOLS | PVC_BEAT_SYMBOLS | OTHER_BEAT_SYMBOLS):
                        beat_samples.append(s_int)
                        beat_symbols.append(sym_str)
                break
            except Exception:
                continue

    record_label: Optional[str] = None
    if dataset_id == "challenge2017":
        refs = load_challenge2017_references(dataset_dir)
        rec_stem = Path(record_name).name
        if rec_stem in refs:
            record_label = CHALLENGE2017_TO_STAGE1[refs[rec_stem]]

    subject_id = resolve_subject_id(dataset_id, record_name, getattr(header, "comments", None))

    return LoadedWFDBRecord(
        dataset_id=dataset_id,
        record_name=record_name,
        subject_id=subject_id,
        fs=float(rec.fs),
        channel_index=ch_idx,
        channel_name=ch_name,
        all_channels=sig_names,
        units=units,
        signal=sig,
        beat_samples=np.asarray(beat_samples, dtype=np.int64),
        beat_symbols=beat_symbols,
        rhythm_transitions=sorted(rhythm_transitions, key=lambda x: x[0]),
        noise_samples=sorted(noise_samples),
        annotation_extension=ann_ext,
        record_label=record_label,
        comments=list(getattr(header, "comments", None) or []),
    )


def _active_rhythm_in_window(
    transitions: List[Tuple[int, str]],
    start_sample: int,
    end_sample: int,
) -> Optional[str]:
    """Determine dominant active WFDB rhythm aux_note in [start_sample, end_sample)."""
    if not transitions:
        return None
    # Active rhythm at start_sample
    current: Optional[str] = None
    for pos, tok in transitions:
        if pos <= start_sample:
            current = tok
        else:
            break

    # Check transitions inside window; if abnormal rhythm appears inside window, prioritize it
    inside = [(pos, tok) for pos, tok in transitions if start_sample < pos < end_sample]
    if not inside:
        return current

    abnormal_inside = [tok for _, tok in inside if RHYTHM_TO_STAGE1.get(tok) not in (None, "normal_rhythm")]
    if abnormal_inside:
        return abnormal_inside[0]
    return inside[-1][1]


def label_window_from_record(
    rec: LoadedWFDBRecord,
    start_sample: int,
    end_sample: int,
) -> Tuple[Optional[str], Optional[str], str]:
    """Map verified record annotations in ``[start_sample, end_sample)`` to Stage 1 & Stage 2 labels.

    Returns ``(stage1_label, stage2_label, provenance_note)``.
    Returns ``None`` for ``stage1_label`` when the dataset provides no verified
    ground-truth label for this window (never invents labels).
    """
    # 1. Challenge 2017 recording-level expert label
    if rec.dataset_id == "challenge2017":
        if rec.record_label is None:
            return None, None, "missing_reference_label"
        return rec.record_label, None, f"challenge2017_reference:{rec.record_label}"

    # 2. Explicit noise markers inside window
    has_noise_marker = any(start_sample <= ns < end_sample for ns in rec.noise_samples)
    if has_noise_marker:
        return "noisy_signal", None, "wfdb_noise_marker"

    # 3. Rhythm-level aux_note context
    active_rhythm = _active_rhythm_in_window(rec.rhythm_transitions, start_sample, end_sample)
    stage2_label = RHYTHM_TO_STAGE2.get(active_rhythm) if active_rhythm else None

    if active_rhythm and active_rhythm in RHYTHM_TO_STAGE1:
        rhythm_stage1 = RHYTHM_TO_STAGE1[active_rhythm]
        if rhythm_stage1 != "normal_rhythm":
            return rhythm_stage1, stage2_label, f"wfdb_rhythm:{active_rhythm}"

    # 4. Beat-level annotations inside window (only when dataset actually has beat symbols)
    mask = (rec.beat_samples >= start_sample) & (rec.beat_samples < end_sample)
    win_syms = [rec.beat_symbols[i] for i in np.where(mask)[0]]

    if rec.dataset_id in ("afdb", "vfdb") and not win_syms:
        # Rhythm-only databases: use verified normal rhythm if active_rhythm == '(N'
        if active_rhythm in ("(N", "(NSR"):
            return "normal_rhythm", stage2_label, f"wfdb_rhythm:{active_rhythm}"
        return None, stage2_label, "no_verified_rhythm_or_beat_label"

    if not win_syms:
        if active_rhythm in ("(N", "(NSR"):
            return "normal_rhythm", stage2_label, f"wfdb_rhythm:{active_rhythm}_no_beats"
        return None, stage2_label, "no_beat_annotations_in_window"

    sym_set = set(win_syms)
    if sym_set & PVC_BEAT_SYMBOLS:
        return "pvc", stage2_label, "wfdb_beat:pvc"
    if sym_set & SV_ECTOPIC_SYMBOLS:
        return "sv_ectopic", stage2_label, "wfdb_beat:sv_ectopic"
    if sym_set & OTHER_BEAT_SYMBOLS:
        return "other_abnormal", stage2_label, "wfdb_beat:other_beat"
    if sym_set & NORMAL_BEAT_SYMBOLS:
        return "normal_rhythm", stage2_label, "wfdb_beat:normal"

    return None, stage2_label, "unmapped_beat_symbols"


@dataclass
class ExtractedWindow:
    """Single preprocessed ECG window with verified provenance metadata."""

    dataset_id: str
    record_name: str
    subject_id: str
    window_index: int
    start_sec: float
    end_sec: float
    orig_fs: float
    channel_name: str
    stage1_label: str
    stage2_label: Optional[str]
    provenance: str
    sqi_score: float
    sqi_acceptable: bool
    normalized_signal: np.ndarray


def extract_labeled_windows(
    rec: LoadedWFDBRecord,
    config: PreprocessingConfig = DEFAULT_PREPROCESSING,
    max_windows_per_record: Optional[int] = None,
) -> List[ExtractedWindow]:
    """Slice a loaded WFDB record into aligned windows with shared preprocessing and verified labels."""
    win_orig = int(round(rec.fs * config.window_seconds))
    step_orig = int(round(rec.fs * config.step_seconds))
    if win_orig <= 0 or step_orig <= 0 or rec.signal.size < win_orig:
        return []

    windows: List[ExtractedWindow] = []
    idx = 0
    for start in range(0, rec.signal.size - win_orig + 1, step_orig):
        if max_windows_per_record is not None and len(windows) >= max_windows_per_record:
            break
        end = start + win_orig
        s1_label, s2_label, provenance = label_window_from_record(rec, start, end)
        if s1_label is None:
            continue

        segment = rec.signal[start:end]
        _, normalized, sqi = preprocess_window(segment, orig_fs=rec.fs, config=config)

        # Do not train normal/arrhythmia classes on corrupted/flatline segments unless labeled noisy_signal
        if not sqi.is_acceptable and s1_label != "noisy_signal":
            continue

        windows.append(
            ExtractedWindow(
                dataset_id=rec.dataset_id,
                record_name=rec.record_name,
                subject_id=rec.subject_id,
                window_index=idx,
                start_sec=round(start / rec.fs, 3),
                end_sec=round(end / rec.fs, 3),
                orig_fs=rec.fs,
                channel_name=rec.channel_name,
                stage1_label=s1_label,
                stage2_label=s2_label,
                provenance=provenance,
                sqi_score=sqi.score,
                sqi_acceptable=sqi.is_acceptable,
                normalized_signal=normalized,
            )
        )
        idx += 1

    return windows
