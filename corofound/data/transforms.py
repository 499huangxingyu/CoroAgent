"""Volume loading and intensity normalisation for chest CT and CCTA."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
import SimpleITK as sitk
import torch
from monai import transforms as mtf

try:  # MONAI >= 1.3
    from monai.data.meta_obj import set_track_meta
except ImportError:  # pragma: no cover - older MONAI
    from monai.data.meta_tensor import set_track_meta

set_track_meta(False)

# Predefined clinical HU windows (paper, Supplementary Methods S2.1)
CT_WINDOWS = (( -1500, 0), (-750, 1250), (-250, 300), (-1500, 500))
# CCTA window (paper, Supplementary Methods S3.1)
CTA_WINDOWS = ((-500, 500),)


def load_volume(path: str) -> np.ndarray:
    """Read a .nii/.nii.gz (or .npy) volume as float32 with depth on axis 0."""
    if path.endswith(".npy"):
        volume = np.load(path)
    elif path.endswith(".pt"):
        volume = torch.load(path).numpy()
    else:
        volume = sitk.GetArrayFromImage(sitk.ReadImage(path))

    volume = np.asarray(volume).astype(np.float32)
    if volume.ndim == 4:  # drop a redundant channel axis if present
        volume = volume[0]
    # (H, W, D) -> (D, H, W) when the depth axis is last
    if volume.shape[0] != 96 and volume.shape[-1] == 96:
        volume = np.transpose(volume, (2, 0, 1))
    return volume


def apply_window(volume: np.ndarray, window: Sequence[int], divide: str = "max") -> np.ndarray:
    """Clip to an HU window and scale to [0, 1].

    ``divide='max'`` reproduces the reference implementation (divide by the
    per-volume maximum); ``divide='range'`` implements Eq. (2)/(4) literally.
    """
    w_min, w_max = float(window[0]), float(window[1])
    volume = np.clip(volume, w_min, w_max) - w_min
    volume = volume[np.newaxis, ...]
    if divide == "max":
        peak = float(volume.max())
        if peak == 0.0:
            raise ValueError("volume is all zero after windowing")
        volume = volume / peak
    else:
        volume = volume / max(w_max - w_min, 1e-6)
    return volume


def build_train_transforms():
    """Standard volumetric augmentations for pretraining."""
    return mtf.Compose(
        [
            mtf.RandRotate90(prob=0.5, spatial_axes=(1, 2)),
            mtf.RandFlip(prob=0.10, spatial_axis=0),
            mtf.RandFlip(prob=0.10, spatial_axis=1),
            mtf.RandFlip(prob=0.10, spatial_axis=2),
            mtf.RandScaleIntensity(factors=0.1, prob=0.5),
            mtf.RandShiftIntensity(offsets=0.1, prob=0.5),
            mtf.ToTensor(dtype=torch.float),
        ]
    )


def build_eval_transforms():
    return mtf.Compose([mtf.ToTensor(dtype=torch.float)])


def to_multichannel(tensor: torch.Tensor, in_channels: int) -> torch.Tensor:
    if in_channels == 1:
        return tensor
    return tensor.repeat(in_channels, 1, 1, 1)


def minmax_normalize(image: np.ndarray, retry_on_degenerate: bool = True) -> Optional[np.ndarray]:
    """Per-volume min-max normalisation; returns None for degenerate volumes."""
    low, high = float(image.min()), float(image.max())
    denom = high - low
    if denom == 0 or not np.isfinite(denom):
        return None
    return (image - low) / denom
