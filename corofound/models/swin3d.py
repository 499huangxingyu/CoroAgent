"""3D Swin Transformer image encoder (torchvision swin3d_b, 1024-d features)."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torchvision
from torchvision.models.video import Swin3D_B_Weights

_WEIGHT_MAP = {
    "k400_imagenet": Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1,
    "kinetics400_imagenet22k": Swin3D_B_Weights.KINETICS400_IMAGENET22K_V1,
    "k400": Swin3D_B_Weights.KINETICS400_V1,
    "kinetics400": Swin3D_B_Weights.KINETICS400_V1,
    "none": None,
    "": None,
}


def resolve_swin_weights(weights: Optional[str]):
    if weights is None:
        return None
    key = str(weights).lower()
    if key not in _WEIGHT_MAP:
        raise ValueError(
            f"unknown swin3d_b weights '{weights}', expected one of {sorted(_WEIGHT_MAP)}"
        )
    return _WEIGHT_MAP[key]


class Swin3DEncoder(nn.Module):
    """Volumetric encoder returning a 1024-dimensional pooled feature vector.

    Input:  (B, 3, D, H, W) float tensor; the 3 channels are identical CT copies.
    Output: (B, 1024)

    The module nests torchvision's model under ``.model`` so that checkpoint keys
    become ``vision_encoder.model.*``, matching the released CoroFound weights.
    """

    def __init__(self, weights: Optional[str] = "k400_imagenet", stochastic_depth_prob: float = 0.1):
        super().__init__()
        tv_weights = resolve_swin_weights(weights)
        # NOTE: torchvision's swin3d_b sets stochastic_depth_prob internally (0.1).
        self.model = torchvision.models.video.swin3d_b(num_classes=400, weights=tv_weights)
        # keep the pooled 1024-d feature instead of the 400-way classifier
        self.model.head = nn.Identity()

    @property
    def out_dim(self) -> int:
        return 1024

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)
