"""Downstream evaluation helpers (shared by training and prediction)."""

from __future__ import annotations

import os
from typing import Dict, List, Tuple

import numpy as np
import torch

from ..evaluation.metrics import (
    aggregate_by_patient,
    binary_metrics,
    bootstrap_ci,
    patient_id_from_path,
    youden_threshold,
)


@torch.no_grad()
def collect_predictions(model, loader, device) -> Tuple[List[str], np.ndarray, np.ndarray]:
    model.eval()
    paths, labels, probs = [], [], []
    for image, label, path in loader:
        image = image.float().to(device)
        logits = model(image)
        prob = torch.softmax(logits, dim=1)[:, 1]
        paths.extend(list(path))
        labels.extend(label.numpy().tolist())
        probs.extend(prob.detach().cpu().numpy().tolist())
    return paths, np.asarray(labels), np.asarray(probs)


def resolve_threshold(threshold, labels, probs) -> float:
    if isinstance(threshold, str) and threshold.lower() == "youden":
        return youden_threshold(labels, probs)
    return float(threshold)


def evaluate_predictions(
    paths, labels, probs, threshold=0.5, bootstrap: int = 1000, seed: int = 42, patient_level_ci: bool = True
) -> Tuple[List[tuple], Dict[str, float], Dict[str, dict]]:
    """Compute metrics, per-sample rows and bootstrap CIs."""
    thr = resolve_threshold(threshold, labels, probs)
    metrics = binary_metrics(labels, probs, thr)

    groups = [patient_id_from_path(p) for p in paths] if patient_level_ci else None
    cis = bootstrap_ci(labels, probs, groups=groups, n_boot=bootstrap, seed=seed, threshold=thr)

    rows = []
    for path, gt, prob in zip(paths, labels, probs):
        rows.append((path, int(gt), int(prob >= thr), float(prob), patient_id_from_path(path)))

    summary = dict(metrics)
    for key in ("acc", "auc", "sen", "spe"):
        summary[f"{key}_std"] = cis[key]["std"]
    summary["threshold"] = thr
    summary["ci"] = cis
    return rows, summary, cis


def summarize_patient_level(paths, labels, probs, threshold=0.5, bootstrap=1000, seed=42):
    agg = aggregate_by_patient(paths, labels, probs)
    thr = resolve_threshold(threshold, agg["labels"], agg["probs"])
    metrics = binary_metrics(agg["labels"], agg["probs"], thr)
    cis = bootstrap_ci(agg["labels"], agg["probs"], groups=None, n_boot=bootstrap, seed=seed, threshold=thr)
    summary = dict(metrics)
    for key in ("acc", "auc", "sen", "spe"):
        summary[f"{key}_std"] = cis[key]["std"]
    summary["ci"] = cis
    summary["n_patients"] = len(agg["patient_ids"])
    return agg, summary
