"""Datasets for pretraining (image + report) and downstream classification."""

from __future__ import annotations

import json
import os
import random
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from .report import restructure_cardiac_report, reverse_vessel_statements, truncate_report
from .transforms import (
    apply_window,
    build_eval_transforms,
    build_train_transforms,
    load_volume,
    minmax_normalize,
    to_multichannel,
)


def _read_json(path: str) -> Dict[str, List[dict]]:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def _resolve_image(record: dict, data_root: str, training: bool) -> str:
    """Resolve a record's image, supporting both single files and directories."""
    image = record["image"] if "image" in record else record["path"]
    image = os.path.join(data_root, image) if data_root else image
    if os.path.isdir(image):
        files = sorted(
            os.path.join(image, name)
            for name in os.listdir(image)
            if name.endswith((".nii", ".nii.gz", ".npy", ".pt"))
        )
        if not files:
            raise FileNotFoundError(f"no volume found in {image}")
        return random.choice(files) if training else files[0]
    return image


class ReportVolumeDataset(Dataset):
    """Image--report pairs used in Stage 1 (chest CT) and Stage 2 (CCTA).

    Expected JSON record::

        {"image": "<dir or file>", "text": "<report .txt>",
         "hr": 0/1,            # Stage 1 cardiac flag (optional)
         "vessels": [0,1,0,0]} # Stage 2 LMCA/LAD/LCX/RCA labels (optional)
    """

    def __init__(
        self,
        json_path: str,
        split: str,
        tokenizer,
        data_root: str = "",
        windows: Sequence[Sequence[int]] = ((-500, 500),),
        augment: bool = False,
        in_channels: int = 3,
        max_length: int = 512,
        restructure_report: bool = True,
        with_vessels: bool = False,
        n_flip: int = 0,
        vessel_max_length: int = 64,
        divide: str = "max",
        limit: Optional[int] = None,
        seed: int = 2024,
    ):
        self.data = _read_json(json_path)
        self.records = list(self.data[split])
        if limit:
            self.records = self.records[:limit]

        self.tokenizer = tokenizer
        self.data_root = data_root
        self.windows = [tuple(w) for w in windows]
        self.in_channels = in_channels
        self.max_length = max_length
        self.restructure_report = restructure_report
        self.with_vessels = with_vessels
        self.n_flip = n_flip
        self.vessel_max_length = vessel_max_length
        self.divide = divide
        self.training = augment
        self.transform = build_train_transforms() if augment else build_eval_transforms()
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def _load_image(self, record: dict) -> torch.Tensor:
        path = _resolve_image(record, self.data_root, self.training)
        volume = load_volume(path)
        window = self.rng.choice(self.windows) if self.training else self.windows[0]
        image = apply_window(volume, window, divide=self.divide)
        image = self.transform(image)
        return to_multichannel(image, self.in_channels)

    def _load_text(self, record: dict):
        text_path = os.path.join(self.data_root, record["text"]) if self.data_root else record["text"]
        with open(text_path, "r", encoding="utf-8") as fh:
            raw = fh.read()

        has_cardiac = int(record.get("hr", 0))
        if self.restructure_report:
            text, has_cardiac = restructure_cardiac_report(raw)
        else:
            text = raw

        text = truncate_report(text, self.tokenizer, self.max_length, rng=self.rng)
        encoded = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding="max_length",
            return_tensors="pt",
        )
        return encoded["input_ids"][0], encoded["attention_mask"][0], has_cardiac

    def __getitem__(self, index: int) -> Dict[str, Any]:
        last_error = None
        for _ in range(20):
            record = self.records[index]
            try:
                image = self._load_image(record)
                input_ids, attention_mask, has_cardiac = self._load_text(record)
                sample = {
                    "image": image,
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "weight": float(1.0 + has_cardiac),
                    "index": index,
                }
                if self.with_vessels:
                    labels = record.get("vessels")
                    if labels is None or len(labels) != 4:
                        raise ValueError(f"record {index} has no valid 4-vessel annotation")
                    statements, targets = reverse_vessel_statements(labels, self.n_flip, rng=self.rng)
                    vessel = self.tokenizer(
                        statements,
                        max_length=self.vessel_max_length,
                        truncation=True,
                        padding="max_length",
                        return_tensors="pt",
                    )
                    sample["vessel_input_ids"] = vessel["input_ids"]
                    sample["vessel_attention_mask"] = vessel["attention_mask"]
                    sample["vessel_targets"] = torch.tensor(targets, dtype=torch.float32)
                return sample
            except Exception as exc:  # corrupt volume / missing report
                last_error = exc
                index = (index + 1) % len(self.records)
        raise RuntimeError(f"failed to load a valid sample: {last_error}")


class ClassificationDataset(Dataset):
    """Downstream task dataset: JSON ``{"train": [...], "test": [...]}`` records
    ``{"path": "...", "label": 0/1}``.

    Preprocessing mirrors the reference downstream code: clip to
    ``[clip_min, clip_max]``, map to [0, 1], per-volume min-max, 3-channel repeat.
    """

    def __init__(
        self,
        json_path: str,
        split: str,
        clip_min: float = -500.0,
        clip_max: float = 500.0,
        in_channels: int = 3,
        limit: Optional[int] = None,
    ):
        self.data = _read_json(json_path)
        self.records = list(self.data[split])
        if limit:
            self.records = self.records[:limit]
        self.clip_min = clip_min
        self.clip_max = clip_max
        self.in_channels = in_channels

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        last_error = None
        for _ in range(20):
            record = self.records[index]
            try:
                path = record["path"]
                label = int(record["label"])
                volume = load_volume(path)

                mask = (volume >= self.clip_min) & (volume <= self.clip_max)
                image = np.where(mask, volume, 0)
                image = np.where(mask, (image - self.clip_min) / (self.clip_max - self.clip_min), 0)
                image = image[np.newaxis, ...]

                image = minmax_normalize(image)
                if image is None or not np.isfinite(image).all():
                    raise ValueError("degenerate volume")

                tensor = torch.as_tensor(image)
                tensor = to_multichannel(tensor, self.in_channels)
                return tensor, label, path
            except Exception as exc:
                last_error = exc
                index = (index + 1) % len(self.records)
        raise RuntimeError(f"failed to load a valid sample: {last_error}")


def stack_samples(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Collate a list of dataset dicts into a batch of stacked tensors."""
    keys = batch[0].keys()
    out: Dict[str, Any] = {}
    for key in keys:
        values = [sample[key] for sample in batch]
        if torch.is_tensor(values[0]):
            out[key] = torch.stack(values)
        elif isinstance(values[0], (int, float, bool)):
            out[key] = torch.tensor(values)
        else:
            out[key] = values
    return out
