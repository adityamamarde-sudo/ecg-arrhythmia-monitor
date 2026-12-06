"""Patient-wise (subject-wise) train / validation / test splitting with leakage guards.

All recordings and windows belonging to the same patient/subject are assigned to
the exact same partition (``train``, ``val``, or ``test``). Never splits randomly
by beat or window.
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from ml.config import SPLIT_MANIFEST_PATH, STAGE1_CLASSES


def create_patient_wise_splits(
    subject_ids: Sequence[str],
    labels: Sequence[str],
    dataset_ids: Sequence[str],
    record_names: Sequence[str],
    val_ratio: float = 0.15,
    test_ratio: float = 0.20,
    seed: int = 42,
    output_path: Optional[Path] = SPLIT_MANIFEST_PATH,
) -> Dict[str, Any]:
    """Assign each unique subject_id to train, val, or test while balancing class coverage.

    Uses a deterministic greedy stratified group assignment so minority classes
    (e.g. ``pvc``, ``sv_ectopic``, ``noisy_signal``) are represented across train/val/test
    whenever at least 3 distinct subjects carry that class.
    """
    if not (len(subject_ids) == len(labels) == len(dataset_ids) == len(record_names)):
        raise ValueError("Input sequences must have identical lengths.")
    if len(subject_ids) == 0:
        raise ValueError("Cannot create splits from zero windows.")

    rng = np.random.default_rng(seed)

    # Aggregate per-subject class counts, datasets, and record names
    subj_class_counts: Dict[str, Counter[str]] = defaultdict(Counter)
    subj_records: Dict[str, set[str]] = defaultdict(set)
    subj_datasets: Dict[str, set[str]] = defaultdict(set)

    for sid, lbl, ds, rec in zip(subject_ids, labels, dataset_ids, record_names):
        subj_class_counts[sid][lbl] += 1
        subj_records[sid].add(f"{ds}/{rec}")
        subj_datasets[sid].add(ds)

    unique_subjects = sorted(subj_class_counts.keys())
    if len(unique_subjects) < 3:
        raise ValueError(
            f"Need at least 3 distinct patients/subjects to build train/val/test splits (got {len(unique_subjects)})."
        )

    total_class_counts = Counter(labels)
    target_ratios = {
        "train": max(0.1, 1.0 - val_ratio - test_ratio),
        "val": val_ratio,
        "test": test_ratio,
    }
    total_windows = len(labels)

    # Sort subjects by rarest class contained, then descending total windows (ties broken deterministically)
    def _subject_sort_key(sid: str) -> Tuple[int, int, float]:
        counts = subj_class_counts[sid]
        rarest = min(total_class_counts[c] for c in counts)
        return (rarest, -sum(counts.values()), float(rng.random()))

    ordered_subjects = sorted(unique_subjects, key=_subject_sort_key)

    split_subjects: Dict[str, List[str]] = {"train": [], "val": [], "test": []}
    split_class_counts: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}
    split_window_counts: Dict[str, int] = {"train": 0, "val": 0, "test": 0}

    # Group-stratified greedy assignment minimizing marginal global error across classes & datasets
    subj_primary_ds = {sid: sorted(subj_datasets[sid])[0] for sid in unique_subjects}
    total_ds_counts = Counter(dataset_ids)
    split_ds_counts: Dict[str, Counter[str]] = {"train": Counter(), "val": Counter(), "test": Counter()}

    def _partition_cost(sp: str, add_counts: Optional[Counter[str]] = None, add_ds: Optional[str] = None, add_n: int = 0) -> float:
        cost = 0.0
        for cls, tot in total_class_counts.items():
            desired = tot * target_ratios[sp]
            proj = split_class_counts[sp].get(cls, 0) + (add_counts.get(cls, 0) if add_counts else 0)
            weight = total_windows / max(tot, 1)
            cost += weight * ((proj - desired) / max(desired, 1.0)) ** 2
        for ds, tot_ds in total_ds_counts.items():
            desired_ds = tot_ds * target_ratios[sp]
            proj_ds = split_ds_counts[sp].get(ds, 0) + (add_n if add_ds == ds else 0)
            cost += 1.5 * ((proj_ds - desired_ds) / max(desired_ds, 1.0)) ** 2
        des_total = total_windows * target_ratios[sp]
        proj_total = split_window_counts[sp] + add_n
        cost += 2.0 * ((proj_total - des_total) / max(des_total, 1.0)) ** 2
        return cost

    for sid in ordered_subjects:
        empty_splits = [sp for sp in ("test", "val", "train") if not split_subjects[sp]]
        s_counts = subj_class_counts[sid]
        s_total = sum(s_counts.values())
        s_ds = subj_primary_ds[sid]

        if empty_splits:
            chosen = empty_splits[0]
        else:
            best_delta = float("inf")
            chosen = "train"
            for sp in ("train", "val", "test"):
                delta = _partition_cost(sp, s_counts, s_ds, s_total) - _partition_cost(sp)
                if delta < best_delta:
                    best_delta = delta
                    chosen = sp

        split_subjects[chosen].append(sid)
        split_class_counts[chosen].update(s_counts)
        split_ds_counts[chosen][s_ds] += s_total
        split_window_counts[chosen] += s_total

    subject_to_split = {
        sid: sp
        for sp, sids in split_subjects.items()
        for sid in sids
    }

    assert_no_patient_leakage(subject_to_split)

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": seed,
        "split_strategy": "patient_wise_stratified_group",
        "target_ratios": target_ratios,
        "total_subjects": len(unique_subjects),
        "total_windows": total_windows,
        "splits": {
            sp: {
                "subject_count": len(split_subjects[sp]),
                "window_count": split_window_counts[sp],
                "subjects": sorted(split_subjects[sp]),
                "records": sorted({r for sid in split_subjects[sp] for r in subj_records[sid]}),
                "class_distribution": {cls: int(split_class_counts[sp].get(cls, 0)) for cls in STAGE1_CLASSES},
            }
            for sp in ("train", "val", "test")
        },
        "subject_to_split": subject_to_split,
    }

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    return manifest


def assert_no_patient_leakage(subject_to_split: Dict[str, str]) -> None:
    """Verify every subject appears in exactly one partition and partitions are disjoint."""
    by_split: Dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    for sid, sp in subject_to_split.items():
        if sp not in by_split:
            raise AssertionError(f"Unexpected split '{sp}' for subject '{sid}'")
        by_split[sp].add(sid)

    if by_split["train"] & by_split["val"]:
        raise AssertionError("Patient leakage detected between train and val")
    if by_split["train"] & by_split["test"]:
        raise AssertionError("Patient leakage detected between train and test")
    if by_split["val"] & by_split["test"]:
        raise AssertionError("Patient leakage detected between val and test")
