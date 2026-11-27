"""Distributed helpers (torch.distributed with optional grad-preserving gather)."""

from __future__ import annotations

import os
from typing import Tuple

import torch
import torch.distributed as dist


def init_distributed() -> Tuple[bool, int, int, int]:
    """Initialise the default process group from torchrun env vars.

    Returns (distributed, rank, world_size, local_rank).
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


def is_main_process() -> bool:
    return not dist.is_initialized() or dist.get_rank() == 0


def barrier() -> None:
    if dist.is_initialized():
        dist.barrier()


def gather_features(image_features: torch.Tensor, text_features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """All-gather features across ranks while keeping gradients (CLIP style)."""
    if not dist.is_initialized() or dist.get_world_size() == 1:
        return image_features, text_features

    import torch.distributed.nn as dist_nn

    all_images = torch.cat(dist_nn.all_gather(image_features), dim=0)
    all_texts = torch.cat(dist_nn.all_gather(text_features), dim=0)
    return all_images, all_texts


def unwrap(model: torch.nn.Module) -> torch.nn.Module:
    return model.module if hasattr(model, "module") else model
