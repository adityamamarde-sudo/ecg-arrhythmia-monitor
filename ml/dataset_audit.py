"""Dataset verification and audit tool for the six PhysioNet ECG databases.

Inspects actual local WFDB headers (.hea), annotation files (.atr/.qrs/.qrsc),
and Challenge 2017 reference labels to report exactly which channels, sampling
rates, beat annotations, rhythm labels, and Stage 1/2 classes each dataset
actually contains on disk. Never invents missing labels.
"""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import wfdb

from ml.config import AUDIT_PATH, DATA_DIR
from ml.datasets import DATASET_REGISTRY, get_dataset_dir
from ml.wfdb_loader import (
    CHALLENGE2017_TO_STAGE1,
    NORMAL_BEAT_SYMBOLS,
    NOISE_MARKERS,
    OTHER_BEAT_SYMBOLS,
    PVC_BEAT_SYMBOLS,
    RHYTHM_TO_STAGE1,
    RHYTHM_TO_STAGE2,
    SV_ECTOPIC_SYMBOLS,
    _clean_aux_note,
    discover_records,
    load_challenge2017_references,
    select_single_lead_channel,
)


def audit_single_dataset(dataset_id: str, data_root: Path = DATA_DIR) -> Dict[str, Any]:
    """Audit one PhysioNet dataset directory on disk."""
    spec = DATASET_REGISTRY[dataset_id]
    ds_dir = get_dataset_dir(dataset_id, data_root)
    records = discover_records(ds_dir)

    if not records:
        return {
            "dataset_id": dataset_id,
            "name": spec.name,
            "physionet_url": spec.physionet_url,
            "status": "not_downloaded",
            "local_dir": str(ds_dir),
            "record_count": 0,
            "verified_sampling_rates_hz": [],
            "verified_channels": {},
            "selected_single_lead_channels": {},
            "verified_beat_symbols": {},
            "verified_rhythm_aux_notes": {},
            "verified_stage1_classes": [],
            "verified_stage2_targets": [],
            "missing_or_unsupported_notes": spec.known_scope_notes,
        }

    fs_counts: Counter[float] = Counter()
    channel_combos: Counter[str] = Counter()
    selected_channels: Counter[str] = Counter()
    beat_symbol_counts: Counter[str] = Counter()
    aux_note_counts: Counter[str] = Counter()
    verified_stage1: set[str] = set()
    verified_stage2: set[str] = set()
    ann_exts_seen: Counter[str] = Counter()
    read_errors: List[str] = []

    c2017_refs = load_challenge2017_references(ds_dir) if dataset_id == "challenge2017" else {}
    if dataset_id == "challenge2017":
        for rec_name in records:
            stem = Path(rec_name).name
            if stem in c2017_refs:
                lbl = CHALLENGE2017_TO_STAGE1[c2017_refs[stem]]
                verified_stage1.add(lbl)
                beat_symbol_counts[f"REF:{c2017_refs[stem]}"] += 1

    for rec_name in records:
        rec_base = ds_dir / rec_name
        try:
            hdr = wfdb.rdheader(str(rec_base))
            fs_counts[float(hdr.fs)] += 1
            sig_names = list(hdr.sig_name or [])
            channel_combos[", ".join(sig_names)] += 1
            _, sel_ch, _ = select_single_lead_channel(sig_names)
            selected_channels[sel_ch] += 1
        except Exception as exc:
            read_errors.append(f"{rec_name} header: {exc}")
            continue

        for ext in spec.annotation_extensions:
            ann_path = rec_base.with_suffix(f".{ext}")
            if ann_path.exists():
                try:
                    ann = wfdb.rdann(str(rec_base), ext)
                    ann_exts_seen[ext] += 1
                    aux_list = ann.aux_note if ann.aux_note is not None else [""] * len(ann.sample)
                    for sym, aux in zip(ann.symbol, aux_list):
                        s = str(sym).strip()
                        if s:
                            beat_symbol_counts[s] += 1
                        if s in NORMAL_BEAT_SYMBOLS:
                            verified_stage1.add("normal_rhythm")
                        elif s in PVC_BEAT_SYMBOLS:
                            verified_stage1.add("pvc")
                        elif s in SV_ECTOPIC_SYMBOLS:
                            verified_stage1.add("sv_ectopic")
                        elif s in OTHER_BEAT_SYMBOLS:
                            verified_stage1.add("other_abnormal")
                        elif s in NOISE_MARKERS:
                            verified_stage1.add("noisy_signal")

                        tok = _clean_aux_note(str(aux))
                        if tok.startswith("("):
                            aux_note_counts[tok] += 1
                            if tok in RHYTHM_TO_STAGE1:
                                verified_stage1.add(RHYTHM_TO_STAGE1[tok])
                            if tok in RHYTHM_TO_STAGE2:
                                verified_stage2.add(RHYTHM_TO_STAGE2[tok])
                    break
                except Exception as exc:
                    read_errors.append(f"{rec_name}.{ext}: {exc}")

    return {
        "dataset_id": dataset_id,
        "name": spec.name,
        "physionet_url": spec.physionet_url,
        "status": "verified_local",
        "local_dir": str(ds_dir),
        "record_count": len(records),
        "records": records,
        "annotation_extensions_found": dict(ann_exts_seen),
        "verified_sampling_rates_hz": sorted(fs_counts.keys()),
        "verified_channels": dict(channel_combos),
        "selected_single_lead_channels": dict(selected_channels),
        "verified_beat_symbols": dict(beat_symbol_counts.most_common()),
        "verified_rhythm_aux_notes": dict(aux_note_counts.most_common()),
        "verified_stage1_classes": sorted(verified_stage1),
        "verified_stage2_targets": sorted(verified_stage2),
        "missing_or_unsupported_notes": spec.known_scope_notes,
        "read_errors": read_errors,
    }


def run_dataset_audit(
    data_root: Path = DATA_DIR,
    output_path: Optional[Path] = AUDIT_PATH,
) -> Dict[str, Any]:
    """Audit all six configured PhysioNet datasets and optionally save JSON report."""
    datasets_report = {
        ds_id: audit_single_dataset(ds_id, data_root=data_root)
        for ds_id in DATASET_REGISTRY
    }
    available_count = sum(1 for d in datasets_report.values() if d["status"] == "verified_local")
    total_records = sum(int(d["record_count"]) for d in datasets_report.values())

    report = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_root": str(data_root),
        "datasets_available_count": available_count,
        "datasets_total_count": len(DATASET_REGISTRY),
        "total_local_records": total_records,
        "datasets": datasets_report,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    summary = run_dataset_audit()
    print(
        f"Audited {summary['datasets_available_count']}/{summary['datasets_total_count']} "
        f"local datasets ({summary['total_local_records']} records) -> {AUDIT_PATH}"
    )
