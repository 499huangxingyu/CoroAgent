"""Checkpoint I/O: safetensors / torch, with prefix normalisation.

The public checkpoints of CoroFound use the following key layout::

    vision_encoder.model.*        # torchvision swin3d_b backbone
    language_encoder.*            # BERT
    mm_vision_proj.{weight,bias}  # 1024 -> 768
    mm_language_proj.{weight,bias}
    logit_scale
    cls_linear.{weight,bias}      # legacy, unused

Downstream checkpoints are ``{vision_encoder.model.*, classifier.*}``.
"""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import torch


def load_state_dict(path: str) -> Dict[str, torch.Tensor]:
    """Load a state dict from .safetensors, .bin, .pt or .pth."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".safetensors":
        from safetensors.torch import load_file

        return load_file(path)
    obj = torch.load(path, map_location="cpu")
    if isinstance(obj, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in obj and isinstance(obj[key], dict):
                return obj[key]
    return obj


def normalise_keys(state: Dict[str, torch.Tensor], drop_prefixes=("module.",)) -> Dict[str, torch.Tensor]:
    out = {}
    for key, value in state.items():
        for prefix in drop_prefixes:
            if key.startswith(prefix):
                key = key[len(prefix):]
        out[key] = value
    return out


def load_weights(
    model: torch.nn.Module,
    path: str,
    strict: bool = False,
    verbose: bool = True,
    keep_prefixes=None,
) -> Tuple[list, list, list]:
    """Load weights into ``model`` and report missing/unexpected/shape-mismatched keys.

    ``keep_prefixes`` optionally whitelists checkpoint key prefixes (e.g. only the
    ``vision_encoder.`` branch when initialising a downstream classifier).
    """
    state = normalise_keys(load_state_dict(path))
    if keep_prefixes:
        state = {k: v for k, v in state.items() if k.startswith(tuple(keep_prefixes))}
    own = model.state_dict()

    filtered = {}
    mismatched = []
    for key, value in state.items():
        if key in own and own[key].shape != value.shape:
            mismatched.append((key, tuple(value.shape), tuple(own[key].shape)))
            continue
        filtered[key] = value

    missing, unexpected = model.load_state_dict(filtered, strict=strict)
    matched = len(set(filtered) & set(own))

    if verbose:
        print(f"[checkpoint] {os.path.basename(path)}: matched {matched}/{len(own)} model tensors "
              f"(checkpoint has {len(state)})")
        print(f"[checkpoint]   missing={len(missing)} unexpected={len(unexpected)} shape_mismatch={len(mismatched)}")
        if mismatched:
            for key, got, want in mismatched[:5]:
                print(f"[checkpoint]   mismatch {key}: ckpt{got} != model{want}")
    return list(missing), list(unexpected), mismatched


def save_state(model: torch.nn.Module, path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    state = model.state_dict()
    if path.endswith(".safetensors"):
        from safetensors.torch import save_file

        save_file({k: v.contiguous() for k, v in state.items()}, path)
    else:
        torch.save(state, path)


def save_training_checkpoint(path: str, model, optimizer, scheduler, step: int, extra: Optional[dict] = None) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "step": step,
    }
    if extra:
        payload.update(extra)
    torch.save(payload, path)


def resume_training_checkpoint(path: str, model, optimizer=None, scheduler=None) -> int:
    payload = torch.load(path, map_location="cpu")
    model.load_state_dict(payload["model"])
    if optimizer is not None and payload.get("optimizer") is not None:
        optimizer.load_state_dict(payload["optimizer"])
    if scheduler is not None and payload.get("scheduler") is not None:
        scheduler.load_state_dict(payload["scheduler"])
    return int(payload.get("step", 0))
