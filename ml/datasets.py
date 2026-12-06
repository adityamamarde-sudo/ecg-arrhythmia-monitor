"""Authoritative registry and metadata for the six supported PhysioNet ECG databases.

Each entry documents the official PhysioNet source, WFDB directory identifier,
typical sampling rate, and known multi-record subject mappings. Actual channels,
beat annotations, and rhythm labels present on disk are verified dynamically by
``ml.dataset_audit`` rather than assumed.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from ml.config import DATA_DIR


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata specification for a public PhysioNet ECG dataset."""

    dataset_id: str
    name: str
    physionet_url: str
    pn_dir: str
    nominal_fs: int
    annotation_extensions: Tuple[str, ...]
    expected_lead_notes: str
    known_scope_notes: str
    # Conservative default list of records for quick verification downloads
    sample_records: Tuple[str, ...]


DATASET_REGISTRY: Dict[str, DatasetSpec] = {
    "mitdb": DatasetSpec(
        dataset_id="mitdb",
        name="MIT-BIH Arrhythmia Database",
        physionet_url="https://physionet.org/content/mitdb/1.0.0/",
        pn_dir="mitdb",
        nominal_fs=360,
        annotation_extensions=("atr",),
        expected_lead_notes="2-channel ambulatory ECG (typically MLII + V1/V2/V4/V5).",
        known_scope_notes=(
            "Contains expert beat annotations (N, L, R, A, a, J, S, V, E, F, /, f, Q, etc.) "
            "and rhythm aux_note markers ((N, (AFIB, (AFL, (VT, (SVTA, (NOD, (B, (BI, (T, etc.). "
            "Records 201 and 202 are from the same subject."
        ),
        sample_records=("100", "101", "106", "118", "119", "200", "201", "202", "207", "209", "210", "221"),
    ),
    "afdb": DatasetSpec(
        dataset_id="afdb",
        name="MIT-BIH Atrial Fibrillation Database",
        physionet_url="https://physionet.org/content/afdb/1.0.0/",
        pn_dir="afdb",
        nominal_fs=250,
        annotation_extensions=("atr", "qrsc", "qrs"),
        expected_lead_notes="2-channel ambulatory ECG (ECG1, ECG2); lead configuration not standardized to Lead I.",
        known_scope_notes=(
            "Provides rhythm annotations in .atr ((AFIB, (AFL, (J, (N) and unlabelled QRS "
            "detections in .qrs/.qrsc. Does NOT provide beat-level PVC vs SVE labels."
        ),
        sample_records=("04015", "04043", "04048", "04126", "04746", "04908"),
    ),
    "challenge2017": DatasetSpec(
        dataset_id="challenge2017",
        name="PhysioNet/CinC Challenge 2017",
        physionet_url="https://physionet.org/content/challenge-2017/1.0.0/",
        pn_dir="challenge-2017/1.0.0/training",
        nominal_fs=300,
        annotation_extensions=(),
        expected_lead_notes="Single-lead AliveCor handheld ECG (Lead I equivalent, sometimes inverted).",
        known_scope_notes=(
            "Provides recording-level labels in REFERENCE.csv: N (Normal), A (AF), "
            "O (Other rhythm), ~ (Noisy). Does NOT provide beat-level PVC/SVE annotations."
        ),
        sample_records=("A00001", "A00002", "A00004", "A00005", "A00008", "A00015", "A00022", "A00034"),
    ),
    "vfdb": DatasetSpec(
        dataset_id="vfdb",
        name="MIT-BIH Malignant Ventricular Arrhythmia Database",
        physionet_url="https://physionet.org/content/vfdb/1.0.0/",
        pn_dir="vfdb",
        nominal_fs=250,
        annotation_extensions=("atr",),
        expected_lead_notes="2-channel ECG (channel names vary by record).",
        known_scope_notes=(
            "Provides rhythm-level annotations in .atr ((VF, (VFIB, (VT, (VFL, (N, (NOD, (B, (ASYS, etc.). "
            "Does not provide standard beat-by-beat AAMI N/S/V annotations across records."
        ),
        sample_records=("418", "419", "420", "421", "422", "424"),
    ),
    "svdb": DatasetSpec(
        dataset_id="svdb",
        name="MIT-BIH Supraventricular Arrhythmia Database",
        physionet_url="https://physionet.org/content/svdb/1.0.0/",
        pn_dir="svdb",
        nominal_fs=128,
        annotation_extensions=("atr",),
        expected_lead_notes="2-channel Holter ECG (ECG1, ECG2) sampled at 128 Hz.",
        known_scope_notes=(
            "Provides beat annotations (N, S, V, etc.) at 128 Hz; must be resampled to target_fs. "
            "Primary source for supraventricular ectopic beats alongside MITDB."
        ),
        sample_records=("800", "801", "802", "803", "804", "805"),
    ),
    "nsrdb": DatasetSpec(
        dataset_id="nsrdb",
        name="MIT-BIH Normal Sinus Rhythm Database",
        physionet_url="https://physionet.org/content/nsrdb/1.0.0/",
        pn_dir="nsrdb",
        nominal_fs=128,
        annotation_extensions=("atr",),
        expected_lead_notes="2-channel long-term ECG (ECG1, ECG2) sampled at 128 Hz.",
        known_scope_notes=(
            "Contains predominantly normal sinus rhythm recordings from subjects without significant "
            "arrhythmias; does NOT support AF, VT, or VF classification on its own."
        ),
        sample_records=("16265", "16272", "16273", "16420", "16483", "16539"),
    ),
}

# Known multi-record subjects in PhysioNet databases to prevent patient leakage across splits.
KNOWN_SUBJECT_ALIASES: Dict[str, Dict[str, str]] = {
    "mitdb": {
        "201": "mitdb_subject_201_202",
        "202": "mitdb_subject_201_202",
    },
}


def get_dataset_dir(dataset_id: str, data_root: Path = DATA_DIR) -> Path:
    """Return the local directory for a given PhysioNet dataset ID."""
    if dataset_id not in DATASET_REGISTRY:
        raise ValueError(f"Unknown dataset_id '{dataset_id}'. Supported: {list(DATASET_REGISTRY)}")
    return Path(data_root) / dataset_id


def resolve_subject_id(dataset_id: str, record_name: str, header_comments: Optional[List[str]] = None) -> str:
    """Resolve a canonical patient/subject identifier for group-wise splitting.

    Uses known multi-record mappings first (e.g. MITDB 201 and 202), then falls
    back to ``<dataset_id>:<record_stem>`` so all windows from the same recording
    and known shared-patient recordings stay in the same split partition.
    """
    stem = Path(record_name).stem
    aliases = KNOWN_SUBJECT_ALIASES.get(dataset_id, {})
    if stem in aliases:
        return aliases[stem]
    return f"{dataset_id}:{stem}"


def list_supported_datasets() -> List[Dict[str, object]]:
    """Return serializable metadata for all six supported PhysioNet datasets."""
    return [
        {
            "dataset_id": spec.dataset_id,
            "name": spec.name,
            "physionet_url": spec.physionet_url,
            "pn_dir": spec.pn_dir,
            "nominal_fs": spec.nominal_fs,
            "annotation_extensions": list(spec.annotation_extensions),
            "expected_lead_notes": spec.expected_lead_notes,
            "known_scope_notes": spec.known_scope_notes,
            "sample_records": list(spec.sample_records),
        }
        for spec in DATASET_REGISTRY.values()
    ]
