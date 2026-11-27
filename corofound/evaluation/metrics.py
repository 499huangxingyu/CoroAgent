"""Binary metrics, Youden thresholding and bootstrap confidence intervals."""

from __future__ import annotations

import csv
import os
from typing import Any, Dict, Optional, Sequence

import numpy as np
from sklearn.metrics import f1_score, roc_auc_score, roc_curve


def binary_metrics(y_true: Sequence[int], y_prob: Sequence[float], threshold: float = 0.5) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    y_pred = (y_prob >= threshold).astype(int)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())

    total = max(len(y_true), 1)
    acc = (tp + tn) / total
    sen = tp / (tp + fn) if (tp + fn) else 0.0
    spe = tn / (tn + fp) if (tn + fp) else 0.0
    ppv = tp / (tp + fp) if (tp + fp) else 0.0
    npv = tn / (tn + fn) if (tn + fn) else 0.0
    auc = roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) == 2 else float("nan")

    return {
        "acc": acc,
        "auc": auc,
        "sen": sen,
        "spe": spe,
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "ppv": ppv,
        "npv": npv,
        "threshold": threshold,
        "n": len(y_true),
        "pos": int((y_true == 1).sum()),
        "neg": int((y_true == 0).sum()),
    }


def youden_threshold(y_true: Sequence[int], y_prob: Sequence[float]) -> float:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    if len(np.unique(y_true)) != 2:
        return 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    return float(thresholds[int(np.argmax(tpr - fpr))])


def bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    groups: Optional[Sequence[str]] = None,
    n_boot: int = 1000,
    seed: int = 42,
    threshold: float = 0.5,
    ci: float = 95.0,
) -> Dict[str, Dict[str, float]]:
    """Patient-level (or sample-level) bootstrap for AUC/F1/ACC/SEN/SPE.

    ``groups`` gives a patient id per sample; resampling is then done per patient
    so that correlated sequences from the same patient stay together.
    """
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    rng = np.random.default_rng(seed)

    if groups is not None:
        groups = np.asarray(groups)
        unique = np.unique(groups)
        index_groups = [np.where(groups == g)[0] for g in unique]
    else:
        index_groups = [np.array([i]) for i in range(len(y_true))]

    collected = {k: [] for k in ("auc", "f1", "acc", "sen", "spe")}
    for _ in range(n_boot):
        picks = rng.integers(0, len(index_groups), size=len(index_groups))
        idx = np.concatenate([index_groups[p] for p in picks])
        yb, pb = y_true[idx], y_prob[idx]
        if len(np.unique(yb)) < 2:
            continue
        m = binary_metrics(yb, pb, threshold)
        for key in collected:
            collected[key].append(m[key])

    lo, hi = (100 - ci) / 2, 100 - (100 - ci) / 2
    out = {}
    for key, values in collected.items():
        arr = np.asarray(values, dtype=float)
        if arr.size == 0:
            out[key] = {"mean": float("nan"), "low": float("nan"), "high": float("nan"), "std": float("nan")}
        else:
            out[key] = {
                "mean": float(arr.mean()),
                "low": float(np.percentile(arr, lo)),
                "high": float(np.percentile(arr, hi)),
                "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
            }
    return out


def patient_id_from_path(path: str) -> str:
    return os.path.basename(os.path.dirname(str(path).strip()))


def aggregate_by_patient(paths, labels, probs) -> Dict[str, Any]:
    """Average sequence probabilities per patient (patient-level prediction)."""
    buckets: Dict[str, list] = {}
    for path, label, prob in zip(paths, labels, probs):
        pid = patient_id_from_path(path)
        bucket = buckets.setdefault(pid, {"label": int(label), "probs": []})
        bucket["probs"].append(float(prob))

    pids = sorted(buckets)
    return {
        "patient_ids": pids,
        "labels": [buckets[p]["label"] for p in pids],
        "probs": [float(np.mean(buckets[p]["probs"])) for p in pids],
        "n_sequences": [len(buckets[p]["probs"]) for p in pids],
    }


def save_predictions_csv(path: str, rows, summary: Dict[str, float], extra_columns=("patient_id",)) -> None:
    """Write per-sample predictions plus a SUMMARY row (reference-compatible layout)."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    header = ["image_path", "gt_label", "pred_label", "pred_prob"] + list(extra_columns)
    metric_cols = ["acc", "auc", "spe", "sen", "f1", "acc_std", "auc_std", "spe_std", "sen_std"]
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header + metric_cols)
        for row in rows:
            writer.writerow(list(row))
        writer.writerow(
            ["SUMMARY", "", "", ""]
            + ["" for _ in extra_columns]
            + [summary.get(key, "") for key in metric_cols]
        )
