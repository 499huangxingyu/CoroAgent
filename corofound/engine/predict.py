"""Standalone inference / evaluation with a trained downstream checkpoint."""

from __future__ import annotations

import json
import os

import torch

from ..data import ClassificationDataset
from ..models import CoroFoundClassifier
from ..utils import setup_seed
from .common import build_loader
from .evaluate import collect_predictions, evaluate_predictions, summarize_patient_level
from ..evaluation.metrics import save_predictions_csv


def load_classifier(weights: str, num_classes: int = 2, hidden_dim: int = 256, dropout: float = 0.3, device="cuda:0"):
    model = CoroFoundClassifier.from_pretrained(
        weights=weights, num_classes=num_classes, hidden_dim=hidden_dim, dropout=dropout, freeze_encoder=True
    )
    return model.to(torch.device(device))


def run(cfg) -> None:
    setup_seed(cfg.seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")

    model = load_classifier(
        weights=cfg.weights,
        num_classes=int(cfg.get("num_classes", 2)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        dropout=float(cfg.get("dropout", 0.3)),
        device=device,
    )

    dataset = ClassificationDataset(
        cfg.data_path,
        cfg.get("split", "test"),
        clip_min=float(cfg.get("clip_min", -500)),
        clip_max=float(cfg.get("clip_max", 500)),
        in_channels=int(cfg.get("in_channels", 3)),
        limit=cfg.get("limit"),
    )
    loader = build_loader(dataset, int(cfg.get("batch_size", 8)), False, int(cfg.get("num_workers", 4)))

    paths, labels, probs = collect_predictions(model, loader, device)
    rows, summary, _ = evaluate_predictions(
        paths,
        labels,
        probs,
        threshold=cfg.get("threshold", 0.5),
        bootstrap=int(cfg.get("bootstrap", 1000)),
        seed=cfg.seed,
        patient_level_ci=bool(cfg.get("patient_level_ci", True)),
    )

    patient_summary = None
    if bool(cfg.get("patient_level", False)):
        _, patient_summary = summarize_patient_level(
            paths, labels, probs, threshold=cfg.get("threshold", 0.5),
            bootstrap=int(cfg.get("bootstrap", 1000)), seed=cfg.seed,
        )

    out_dir = cfg.out_dir
    os.makedirs(out_dir, exist_ok=True)
    save_predictions_csv(os.path.join(out_dir, "test_log.csv"), rows, summary)
    with open(os.path.join(out_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"sample_level": summary, "patient_level": patient_summary}, fh, indent=2, ensure_ascii=False)

    print(
        f"AUC {summary['auc']:.4f} | ACC {summary['acc']:.4f} | "
        f"SEN {summary['sen']:.4f} | SPE {summary['spe']:.4f} | F1 {summary['f1']:.4f} "
        f"| threshold {summary['threshold']:.4f}",
        flush=True,
    )
    if patient_summary:
        print(
            f"[patient] AUC {patient_summary['auc']:.4f} | F1 {patient_summary['f1']:.4f} "
            f"| n={patient_summary['n_patients']}",
            flush=True,
        )
