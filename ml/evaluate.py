"""Evaluation metrics and confusion-matrix reporting for Stage 1 and Stage 2 classifiers."""

from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)


def compute_classification_report(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    class_names: Sequence[str],
    dataset_ids: Optional[Sequence[str]] = None,
    split_name: str = "test",
) -> Dict[str, Any]:
    """Compute honest per-class precision, recall, F1, support, and confusion matrix."""
    y_t = list(y_true)
    y_p = list(y_pred)
    labels = list(class_names)

    prec, rec, f1, sup = precision_recall_fscore_support(
        y_t,
        y_p,
        labels=labels,
        zero_division=0,
    )
    cm = confusion_matrix(y_t, y_p, labels=labels)

    per_class: Dict[str, Dict[str, Any]] = {}
    present_indices: List[int] = []
    for idx, cls in enumerate(labels):
        support_val = int(sup[idx])
        if support_val > 0:
            present_indices.append(idx)
        per_class[cls] = {
            "precision": round(float(prec[idx]), 4),
            "recall": round(float(rec[idx]), 4),
            "f1_score": round(float(f1[idx]), 4),
            "support": support_val,
        }

    macro_f1_present = (
        float(np.mean([f1[i] for i in present_indices])) if present_indices else 0.0
    )
    _, _, wf1, _ = precision_recall_fscore_support(
        y_t,
        y_p,
        labels=[labels[i] for i in present_indices] if present_indices else labels,
        average="weighted",
        zero_division=0,
    )

    present_labels = [labels[i] for i in present_indices]
    bal_acc = (
        float(balanced_accuracy_score(y_t, y_p))
        if len(set(y_t)) >= 2
        else float(accuracy_score(y_t, y_p)) if y_t else 0.0
    )

    report: Dict[str, Any] = {
        "evaluation_split": split_name,
        "total_samples": len(y_t),
        "classes_evaluated": labels,
        "classes_present_in_split": present_labels,
        "accuracy": round(float(accuracy_score(y_t, y_p)), 4) if y_t else 0.0,
        "balanced_accuracy": round(bal_acc, 4),
        "macro_f1_present_classes": round(macro_f1_present, 4),
        "weighted_f1": round(float(wf1), 4) if y_t else 0.0,
        "per_class": per_class,
        "confusion_matrix": {
            "labels": labels,
            "matrix": cm.tolist(),
        },
    }

    if dataset_ids is not None and len(dataset_ids) == len(y_t):
        ds_breakdown: Dict[str, Dict[str, Any]] = {}
        unique_ds = sorted(set(dataset_ids))
        for ds in unique_ds:
            idxs = [i for i, d in enumerate(dataset_ids) if d == ds]
            sub_t = [y_t[i] for i in idxs]
            sub_p = [y_p[i] for i in idxs]
            ds_breakdown[ds] = {
                "samples": len(idxs),
                "accuracy": round(float(accuracy_score(sub_t, sub_p)), 4),
                "present_classes": sorted(set(sub_t)),
            }
        report["per_dataset_breakdown"] = ds_breakdown

    return report
