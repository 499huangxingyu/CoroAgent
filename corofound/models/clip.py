"""CoroFound CLIP model: 3D Swin image encoder + BERT report encoder.

Implements the objectives described in the paper:

* Stage-1: cardiac-relevance weighted symmetric InfoNCE,
  ``L1 = 0.5 * (L_IT + L_TI)`` with ``w_i = 1 + c_i``.
* Stage-2: global InfoNCE + vessel-level unreality supervision,
  ``L2 = L_CLIP + lambda * L_US`` (lambda = 0.2 by default).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel

from ..utils.distributed import gather_features
from .swin3d import Swin3DEncoder


@dataclass
class CoroFoundCLIPConfig:
    text_model: str = "bert-base-uncased"
    projection_dim: int = 768
    image_weights: Optional[str] = "k400_imagenet"
    image_stochastic_depth: float = 0.1
    logit_scale_init: float = 0.07
    use_gather: bool = True
    freeze_image: bool = False
    freeze_text: bool = False
    vessel_loss_weight: float = 0.2
    extra: dict = field(default_factory=dict)


class CoroFoundCLIP(nn.Module):
    """Two-tower CLIP model used in both pretraining stages."""

    def __init__(self, config: Optional[CoroFoundCLIPConfig] = None, **overrides):
        super().__init__()
        if config is None:
            config = CoroFoundCLIPConfig(**overrides)
        self.config = config

        self.vision_encoder = Swin3DEncoder(
            weights=config.image_weights,
            stochastic_depth_prob=config.image_stochastic_depth,
        )
        self.language_encoder = AutoModel.from_pretrained(config.text_model)
        text_hidden = self.language_encoder.config.hidden_size

        self.mm_vision_proj = nn.Linear(self.vision_encoder.out_dim, config.projection_dim)
        self.mm_language_proj = nn.Linear(text_hidden, config.projection_dim)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1.0 / config.logit_scale_init))
        self.vessel_loss_weight = config.vessel_loss_weight

        if config.freeze_image:
            for param in self.vision_encoder.parameters():
                param.requires_grad = False
        if config.freeze_text:
            for param in self.language_encoder.parameters():
                param.requires_grad = False

    # ------------------------------------------------------------------ encoding
    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        feats = self.vision_encoder(images)
        return F.normalize(self.mm_vision_proj(feats), dim=-1)

    def encode_text(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        hidden = self.language_encoder(input_ids=input_ids, attention_mask=attention_mask)["last_hidden_state"]
        feats = self.mm_language_proj(hidden[:, 0])
        return F.normalize(feats, dim=-1)

    # --------------------------------------------------------------------- losses
    def _gather(self, image_features, text_features, labels):
        if self.config.use_gather:
            image_features, text_features = gather_features(image_features, text_features)
        return image_features, text_features

    def forward(
        self,
        images: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
        sample_weights: Optional[torch.Tensor] = None,
        vessel_input_ids: Optional[torch.Tensor] = None,
        vessel_attention_mask: Optional[torch.Tensor] = None,
        vessel_targets: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> dict:
        image_features = self.encode_image(images)
        text_features = self.encode_text(input_ids, attention_mask)

        image_features, text_features = self._gather(image_features, text_features, labels)
        n_pairs = image_features.shape[0]
        if labels is None:
            labels = torch.arange(n_pairs, device=image_features.device)

        logits_per_image = self.logit_scale * image_features @ text_features.t()
        logits_per_text = logits_per_image.t()

        loss_image = F.cross_entropy(logits_per_image, labels, reduction="none")
        loss_text = F.cross_entropy(logits_per_text, labels, reduction="none")
        if sample_weights is not None:
            loss_image = loss_image * sample_weights
            loss_text = loss_text * sample_weights
        clip_loss = 0.5 * (loss_image.mean() + loss_text.mean())

        out = {"clip_loss": clip_loss, "loss": clip_loss, "logits": 0.5 * (logits_per_image + logits_per_text)}

        if vessel_input_ids is not None and vessel_targets is not None:
            vessel_loss, vessel_logits = self.vessel_loss(
                image_features, vessel_input_ids, vessel_attention_mask, vessel_targets
            )
            out["vessel_loss"] = vessel_loss
            out["vessel_logits"] = vessel_logits
            out["loss"] = clip_loss + self.vessel_loss_weight * vessel_loss
        return out

    def vessel_loss(self, image_features, vessel_input_ids, vessel_attention_mask, vessel_targets):
        """Binary verification of (possibly reversed) vessel statements."""
        batch, n_vessel, seq_len = vessel_input_ids.shape
        flat_ids = vessel_input_ids.reshape(batch * n_vessel, seq_len)
        flat_mask = vessel_attention_mask.reshape(batch * n_vessel, seq_len)
        vessel_text = self.encode_text(flat_ids, flat_mask).reshape(batch, n_vessel, -1)

        image_expanded = image_features.unsqueeze(1)  # (B, 1, D)
        logits = self.logit_scale * (image_expanded * vessel_text).sum(dim=-1)  # (B, V)
        targets = vessel_targets.to(logits.device).float()
        return F.binary_cross_entropy_with_logits(logits, targets), logits

    # ------------------------------------------------------------------ utilities
    def trainable_parameters(self):
        return [p for p in self.parameters() if p.requires_grad]

    @torch.no_grad()
    def extract_features(self, images: torch.Tensor) -> torch.Tensor:
        """1024-d image embedding used by downstream heads / survival models."""
        return self.vision_encoder(images)
