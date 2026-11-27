"""Export 1024-d CoroFound image features for survival / prognosis modelling."""

from __future__ import annotations

import os

import numpy as np
import torch

from ..data import ClassificationDataset
from ..models import CoroFoundClassifier
from ..utils import setup_seed
from .common import build_loader


def run(cfg) -> None:
    setup_seed(cfg.seed)
    device = torch.device(cfg.get("device", "cuda:0") if torch.cuda.is_available() else "cpu")

    model = CoroFoundClassifier.from_pretrained(
        weights=cfg.weights,
        num_classes=2,
        freeze_encoder=True,
    ).to(device)
    model.vision_encoder.eval()

    split = cfg.get("split", "train")
    dataset = ClassificationDataset(
        cfg.data_path, split,
        clip_min=float(cfg.get("clip_min", -500)),
        clip_max=float(cfg.get("clip_max", 500)),
        in_channels=int(cfg.get("in_channels", 3)),
        limit=cfg.get("limit"),
    )
    loader = build_loader(dataset, int(cfg.get("batch_size", 8)), False, int(cfg.get("num_workers", 4)))

    feats, labels, paths = [], [], []
    with torch.no_grad():
        for image, label, path in loader:
            image = image.float().to(device)
            features = model.vision_encoder(image)
            feats.append(features.cpu().numpy())
            labels.extend(label.numpy().tolist())
            paths.extend(list(path))

    features = np.concatenate(feats, axis=0)
    os.makedirs(os.path.dirname(os.path.abspath(cfg.out_path)), exist_ok=True)
    np.savez_compressed(
        cfg.out_path,
        features=features,
        labels=np.asarray(labels),
        paths=np.asarray(paths),
    )
    print(f"[export] {features.shape} features -> {cfg.out_path}", flush=True)
