"""Shared training utilities."""

from __future__ import annotations

import math
from typing import Optional

import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup


def build_loader(dataset, batch_size: int, shuffle: bool, num_workers: int = 4, collate_fn=None) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=shuffle,
        collate_fn=collate_fn,
        persistent_workers=num_workers > 0,
    )


def build_optimizer(model, lr: float, weight_decay: float, backbone_lr: Optional[float] = None):
    if backbone_lr is None:
        params = [p for p in model.parameters() if p.requires_grad]
        return torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)

    groups = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        group_lr = backbone_lr if "vision_encoder" in name else lr
        groups.setdefault(group_lr, []).append(param)
    param_groups = [{"params": params, "lr": group_lr} for group_lr, params in groups.items()]
    return torch.optim.AdamW(param_groups, lr=lr, weight_decay=weight_decay)


def build_scheduler(optimizer, total_steps: int, warmup_ratio: float = 0.03):
    warmup_steps = int(math.ceil(total_steps * warmup_ratio))
    return get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)


def autocast_context(device: torch.device, precision: str = "bf16"):
    if precision in ("bf16", "bfloat16") and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    if precision in ("fp16", "float16") and device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    return torch.autocast("cpu", enabled=False)


def move_to_device(batch: dict, device: torch.device) -> dict:
    out = {}
    for key, value in batch.items():
        out[key] = value.to(device, non_blocking=True) if torch.is_tensor(value) else value
    return out


class RunningMeter:
    def __init__(self):
        self.total = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1):
        self.total += float(value) * n
        self.count += n

    @property
    def avg(self) -> float:
        return self.total / self.count if self.count else 0.0

    def reset(self):
        self.total, self.count = 0.0, 0
