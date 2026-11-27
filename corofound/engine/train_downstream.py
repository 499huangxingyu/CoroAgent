"""Downstream adaptation: frozen CoroFound encoder + MLP head.

Follows the paper protocol (Supplementary Methods S4):
1. split the training cohort at patient level (90/10) with stratification;
2. select the best number of epochs on the internal validation subset;
3. optionally reinitialise and retrain on the full training cohort for that
   number of epochs;
4. report final metrics on the independent test cohort.
"""

from __future__ import annotations

import csv
import json
import os
from typing import List, Optional

import numpy as np
import torch
from sklearn.model_selection import train_test_split

from ..data import ClassificationDataset
from ..evaluation.metrics import patient_id_from_path, save_predictions_csv
from ..models import CoroFoundClassifier
from ..utils import is_main_process, setup_seed
from .common import build_loader, build_optimizer
from .evaluate import collect_predictions, evaluate_predictions, summarize_patient_level


def _patient_split(data_path: str, out_dir: str, val_ratio: float, seed: int, split_key: str = "train"):
    """Write patient-level stratified train/val json files; return their paths."""
    with open(data_path, "r", encoding="utf-8") as fh:
        payload = json.load(fh)

    records = payload[split_key]
    per_patient = {}
    for record in records:
        pid = patient_id_from_path(record["path"])
        per_patient.setdefault(pid, []).append(record)

    patient_ids = sorted(per_patient)
    patient_labels = [int(per_patient[p][0]["label"]) for p in patient_ids]

    train_pids, val_pids = train_test_split(
        patient_ids, test_size=val_ratio, random_state=seed, stratify=patient_labels
    )
    train_records = [r for p in train_pids for r in per_patient[p]]
    val_records = [r for p in val_pids for r in per_patient[p]]

    os.makedirs(out_dir, exist_ok=True)
    train_path = os.path.join(out_dir, "split_train.json")
    val_path = os.path.join(out_dir, "split_val.json")
    with open(train_path, "w", encoding="utf-8") as fh:
        json.dump({"train": train_records}, fh)
    with open(val_path, "w", encoding="utf-8") as fh:
        json.dump({"train": val_records}, fh)

    print(
        f"[split] {len(train_pids)} train patients / {len(val_pids)} val patients "
        f"({len(train_records)} / {len(val_records)} sequences)",
        flush=True,
    )
    return train_path, val_path


def _train_epoch(model, loader, optimizer, device):
    model.train()
    if model.freeze_encoder:
        model.vision_encoder.eval()  # keep frozen backbone deterministic (no stochastic depth)
    criterion = torch.nn.CrossEntropyLoss()
    total_loss, correct, count = 0.0, 0, 0
    for image, label, _ in loader:
        image = image.float().to(device)
        label = label.long().to(device)
        logits = model(image)
        loss = criterion(logits, label)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * label.size(0)
        correct += (logits.argmax(1) == label).sum().item()
        count += label.size(0)
    return total_loss / max(count, 1), correct / max(count, 1)


def run(cfg) -> None:
    setup_seed(cfg.seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")
    out_dir = cfg.out_dir
    model_dir = os.path.join(out_dir, "model")
    test_dir = os.path.join(out_dir, "test")
    os.makedirs(model_dir, exist_ok=True)
    os.makedirs(test_dir, exist_ok=True)

    data_path = cfg.data_path
    val_ratio = float(cfg.get("val_ratio", 0.1))

    if val_ratio > 0:
        train_json, val_json = _patient_split(data_path, out_dir, val_ratio, cfg.seed)
        train_split = val_split = "train"
    else:
        train_json = val_json = data_path
        train_split = "train"
        val_split = "test"

    def make_loader(json_path, split, shuffle):
        dataset = ClassificationDataset(
            json_path,
            split,
            clip_min=float(cfg.get("clip_min", -500)),
            clip_max=float(cfg.get("clip_max", 500)),
            in_channels=int(cfg.get("in_channels", 3)),
            limit=cfg.get("train_limit") if shuffle else cfg.get("test_limit"),
        )
        return build_loader(dataset, cfg.batch_size, shuffle, cfg.num_workers)

    train_loader = make_loader(train_json, train_split, True)
    val_loader = make_loader(val_json, val_split, False)

    model = CoroFoundClassifier.from_pretrained(
        weights=cfg.encoder_weights,
        num_classes=int(cfg.get("num_classes", 2)),
        hidden_dim=int(cfg.get("hidden_dim", 256)),
        dropout=float(cfg.get("dropout", 0.3)),
        freeze_encoder=bool(cfg.get("freeze_encoder", True)),
        image_weights=cfg.get("image_weights"),
    ).to(device)

    optimizer = build_optimizer(
        model,
        lr=float(cfg.get("head_lr", 5e-5)),
        weight_decay=float(cfg.get("weight_decay", 5e-4)),
        backbone_lr=cfg.get("backbone_lr"),
    )

    epochs = int(cfg.get("epochs", 50))
    log_path = os.path.join(out_dir, "csv_log.csv")
    with open(log_path, "w", newline="") as fh:
        csv.writer(fh).writerow(["epoch", "train_loss", "train_acc", "val_acc", "val_auc", "val_sen", "val_spe"])

    best_auc, best_epoch, best_path = -1.0, 0, None
    for epoch in range(epochs):
        loss, train_acc = _train_epoch(model, train_loader, optimizer, device)
        paths, labels, probs = collect_predictions(model, val_loader, device)
        metrics = evaluate_predictions(paths, labels, probs, threshold=0.5, bootstrap=200)[1]

        with open(log_path, "a", newline="") as fh:
            csv.writer(fh).writerow(
                [epoch, f"{loss:.6f}", f"{train_acc:.4f}", f"{metrics['acc']:.4f}",
                 f"{metrics['auc']:.4f}", f"{metrics['sen']:.4f}", f"{metrics['spe']:.4f}"]
            )
        print(
            f"epoch {epoch}: loss {loss:.4f} train_acc {train_acc:.4f} "
            f"val_acc {metrics['acc']:.4f} val_auc {metrics['auc']:.4f}",
            flush=True,
        )

        candidate = os.path.join(model_dir, f"{epoch}_{metrics['auc']:.4f}_model.pth")
        torch.save(model.state_dict(), candidate)
        if metrics["auc"] > best_auc:
            best_auc, best_epoch, best_path = metrics["auc"], epoch, candidate
        else:
            os.remove(candidate)

    print(f"[select] best epoch {best_epoch} with val AUC {best_auc:.4f}", flush=True)

    if val_ratio > 0 and bool(cfg.get("retrain_full", False)):
        print(f"[retrain] full training cohort for {best_epoch + 1} epochs", flush=True)
        full_loader = make_loader(data_path, "train", True)
        model = CoroFoundClassifier.from_pretrained(
            weights=cfg.encoder_weights,
            num_classes=int(cfg.get("num_classes", 2)),
            hidden_dim=int(cfg.get("hidden_dim", 256)),
            dropout=float(cfg.get("dropout", 0.3)),
            freeze_encoder=bool(cfg.get("freeze_encoder", True)),
            image_weights=cfg.get("image_weights"),
        ).to(device)
        optimizer = build_optimizer(
            model,
            lr=float(cfg.get("head_lr", 5e-5)),
            weight_decay=float(cfg.get("weight_decay", 5e-4)),
            backbone_lr=cfg.get("backbone_lr"),
        )
        for epoch in range(best_epoch + 1):
            loss, train_acc = _train_epoch(model, full_loader, optimizer, device)
            print(f"  retrain epoch {epoch}: loss {loss:.4f} acc {train_acc:.4f}", flush=True)
        best_path = os.path.join(model_dir, f"final_full_{best_epoch + 1}ep.pth")
        torch.save(model.state_dict(), best_path)

    # ---------------------------------------------------------------- final test
    if best_path is not None:
        model.load_state_dict(torch.load(best_path, map_location="cpu"))
    model.to(device)

    test_loader = make_loader(data_path, "test", False)
    paths, labels, probs = collect_predictions(model, test_loader, device)
    rows, summary, _ = evaluate_predictions(
        paths, labels, probs, threshold=cfg.get("threshold", 0.5),
        bootstrap=int(cfg.get("bootstrap", 1000)), seed=cfg.seed,
    )
    patient_summary = None
    if bool(cfg.get("patient_level", False)):
        _, patient_summary = summarize_patient_level(
            paths, labels, probs, threshold=cfg.get("threshold", 0.5),
            bootstrap=int(cfg.get("bootstrap", 1000)), seed=cfg.seed,
        )

    save_predictions_csv(os.path.join(test_dir, "test_log.csv"), rows, summary)
    with open(os.path.join(test_dir, "summary.json"), "w", encoding="utf-8") as fh:
        json.dump({"sample_level": summary, "patient_level": patient_summary}, fh, indent=2, ensure_ascii=False)

    with open(os.path.join(test_dir, "summary.txt"), "w", encoding="utf-8") as fh:
        fh.write(f"Dataset: {os.path.basename(data_path)}\nModel: {os.path.basename(best_path or 'n/a')}\n\n")
        fh.write(f"ACC: {summary['acc']:.4f} +/- {summary.get('acc_std', 0):.4f}\n")
        fh.write(f"AUC: {summary['auc']:.4f} +/- {summary.get('auc_std', 0):.4f}\n")
        fh.write(f"SEN: {summary['sen']:.4f} +/- {summary.get('sen_std', 0):.4f}\n")
        fh.write(f"SPE: {summary['spe']:.4f} +/- {summary.get('spe_std', 0):.4f}\n")
        fh.write(f"F1 : {summary['f1']:.4f}\n")
        if patient_summary:
            fh.write("\n[patient level]\n")
            fh.write(f"AUC: {patient_summary['auc']:.4f}  F1: {patient_summary['f1']:.4f}  n={patient_summary['n_patients']}\n")

    print("\n===== test ===== ", flush=True)
    print(f"AUC {summary['auc']:.4f} | ACC {summary['acc']:.4f} | SEN {summary['sen']:.4f} | SPE {summary['spe']:.4f}", flush=True)
    if patient_summary:
        print(f"[patient] AUC {patient_summary['auc']:.4f} | F1 {patient_summary['f1']:.4f}", flush=True)
