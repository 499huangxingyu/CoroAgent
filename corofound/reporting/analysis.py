"""Evaluation of report-based MACE scores (prognosis / risk stratification)."""

from __future__ import annotations

import csv
import json
import os
from typing import Dict, List

import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score


def _to_float(value, default=None):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def build_derived_labels(rows: List[Dict], horizon_months: float = 48.0) -> List[Dict]:
    """Derive a 0/1 label at a fixed follow-up horizon from time + event columns."""
    kept = []
    for row in rows:
        duration = _to_float(row.get("interval_month"))
        event = _to_float(row.get("cutoff_mace"))
        if duration is None:
            continue
        if duration >= horizon_months:
            label = 0
        elif event == 1:
            label = 1
        else:
            continue
        row = dict(row)
        row["derived_label"] = int(label)
        row["duration"] = float(duration)
        row["event"] = int(event or 0)
        row["score"] = int(_to_float(row.get("score"), 1))
        row["prob"] = float(_to_float(row.get("prob"), 0.0))
        kept.append(row)
    return kept


def _binary_metrics(y_true, y_pred) -> Dict[str, float]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "acc": (tp + tn) / max(len(y_true), 1),
        "sen": tp / (tp + fn) if (tp + fn) else 0.0,
        "spe": tn / (tn + fp) if (tn + fp) else 0.0,
        "ppv": tp / (tp + fp) if (tp + fp) else 0.0,
        "npv": tn / (tn + fn) if (tn + fn) else 0.0,
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def run(cfg) -> None:
    scores_csv = cfg.scores_csv
    with open(scores_csv, "r", encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))

    rows = build_derived_labels(rows, float(cfg.get("horizon_months", 48)))
    if not rows:
        raise RuntimeError("no rows with valid follow-up time / event information")

    y_true = np.array([r["derived_label"] for r in rows])
    score = np.array([r["score"] for r in rows])
    prob = np.array([r["prob"] for r in rows])
    composite = score * float(cfg.get("score_weight", 2.5)) + prob * float(cfg.get("prob_weight", 5.0))

    risk_group = (score >= int(cfg.get("high_risk_score", 2))).astype(int)
    metrics = _binary_metrics(y_true, risk_group)
    metrics["auc_binary_group"] = float(roc_auc_score(y_true, risk_group)) if len(np.unique(y_true)) == 2 else float("nan")
    metrics["auc_score"] = float(roc_auc_score(y_true, score))
    metrics["auc_prob"] = float(roc_auc_score(y_true, prob))
    metrics["auc_composite"] = float(roc_auc_score(y_true, composite))
    metrics["mace_rate_by_score"] = {
        int(s): float(y_true[score == s].mean()) for s in np.unique(score) if (score == s).sum() > 0
    }
    metrics["n"] = int(len(rows))
    metrics["pos"] = int((y_true == 1).sum())
    metrics["neg"] = int((y_true == 0).sum())

    survival = {}
    try:
        from ..evaluation.survival import c_index, logrank_pvalue

        survival["c_index_score"] = c_index([r["duration"] for r in rows], y_true, score)
        survival["c_index_prob"] = c_index([r["duration"] for r in rows], y_true, prob)
        survival["logrank_p"] = logrank_pvalue([r["duration"] for r in rows], y_true, risk_group)
        metrics.update({f"survival_{k}": v for k, v in survival.items()})
    except ImportError:
        print("[warn] lifelines unavailable, skipping C-index / log-rank", flush=True)

    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as fh:
        json.dump(metrics, fh, indent=2, ensure_ascii=False)

    with open(os.path.join(out_dir, "analysis_report.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Report-based MACE scoring | n={metrics['n']} (pos={metrics['pos']}, neg={metrics['neg']})\n")
        fh.write(f"AUC (continuous score) : {metrics['auc_score']:.4f}\n")
        fh.write(f"AUC (prob)             : {metrics['auc_prob']:.4f}\n")
        fh.write(f"AUC (composite)        : {metrics['auc_composite']:.4f}\n")
        fh.write(f"AUC (score>=2 group)   : {metrics['auc_binary_group']:.4f}\n")
        fh.write(
            f"ACC {metrics['acc']:.4f}  SEN {metrics['sen']:.4f}  "
            f"SPE {metrics['spe']:.4f}  PPV {metrics['ppv']:.4f}  NPV {metrics['npv']:.4f}\n"
        )
        fh.write(f"MACE rate by score     : {metrics['mace_rate_by_score']}\n")
        for key, value in survival.items():
            fh.write(f"{key}: {value:.4f}\n")

    print(json.dumps(metrics, indent=2, ensure_ascii=False), flush=True)
