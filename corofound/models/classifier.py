"""Frozen-encoder classifier used for downstream tasks."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from ..utils.checkpoint import load_weights
from .swin3d import Swin3DEncoder


def build_head(in_dim: int = 1024, num_classes: int = 2, hidden_dim: int = 256, dropout: float = 0.3) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.ReLU(inplace=True),
        nn.Dropout(dropout),
        nn.Linear(hidden_dim, num_classes),
    )


class CoroFoundClassifier(nn.Module):
    """``frozen CoroFound encoder + MLP head`` (paper, downstream adaptation).

    State-dict keys match the released downstream checkpoints:
    ``vision_encoder.model.*`` and ``classifier.*``.
    """

    def __init__(
        self,
        num_classes: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        image_weights: Optional[str] = None,
        freeze_encoder: bool = True,
    ):
        super().__init__()
        self.vision_encoder = Swin3DEncoder(weights=image_weights)
        self.classifier = build_head(self.vision_encoder.out_dim, num_classes, hidden_dim, dropout)
        self.freeze_encoder = freeze_encoder
        if freeze_encoder:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False

    @classmethod
    def from_pretrained(
        cls,
        weights: str,
        num_classes: int = 2,
        hidden_dim: int = 256,
        dropout: float = 0.3,
        freeze_encoder: bool = True,
        image_weights: Optional[str] = None,
        strict: bool = False,
        verbose: bool = True,
    ) -> "CoroFoundClassifier":
        """Load a downstream ``.pth`` or a pretraining ``.safetensors`` checkpoint.

        For pretraining checkpoints only the ``vision_encoder.*`` tensors are used;
        the head is freshly initialised.
        """
        model = cls(
            num_classes=num_classes,
            hidden_dim=hidden_dim,
            dropout=dropout,
            image_weights=image_weights,
            freeze_encoder=freeze_encoder,
        )
        if weights is not None:
            load_weights(
                model,
                weights,
                strict=strict,
                verbose=verbose,
                keep_prefixes=("vision_encoder.", "classifier."),
            )
        return model

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        if self.freeze_encoder:
            with torch.no_grad():
                features = self.vision_encoder(images)
        else:
            features = self.vision_encoder(images)
        return self.classifier(features)

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        return self.vision_encoder(images)
