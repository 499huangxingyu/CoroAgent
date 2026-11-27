"""Configuration helpers: YAML loading with dotted-key overrides."""

from __future__ import annotations

import copy
import json
import os
from typing import Any, Dict, Iterable, Optional

import yaml


class Config(dict):
    """Dict with attribute access and recursive conversion of nested dicts."""

    def __init__(self, *args, **kwargs):
        super().__init__()
        for k, v in dict(*args, **kwargs).items():
            self[k] = v

    def __setitem__(self, key, value):
        if isinstance(value, dict) and not isinstance(value, Config):
            value = Config(value)
        elif isinstance(value, (list, tuple)):
            value = [Config(v) if isinstance(v, dict) else v for v in value]
        super().__setitem__(key, value)

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as exc:  # pragma: no cover - defensive
            raise AttributeError(key) from exc

    def __setattr__(self, key, value):
        self[key] = value

    def copy(self) -> "Config":
        return Config(copy.deepcopy(dict(self)))


def _coerce(value: str) -> Any:
    """Best-effort conversion of a CLI string to a Python value."""
    low = value.lower()
    if low in ("true", "false"):
        return low == "true"
    if low in ("none", "null"):
        return None
    try:
        if value.strip().startswith("[") or value.strip().startswith("{"):
            return json.loads(value)
    except (ValueError, json.JSONDecodeError):
        pass
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        return value


def set_by_path(cfg: Config, dotted_key: str, value: Any) -> None:
    parts = dotted_key.split(".")
    node = cfg
    for part in parts[:-1]:
        if part not in node or not isinstance(node[part], Config):
            node[part] = Config()
        node = node[part]
    node[parts[-1]] = value


def load_config(path: str, overrides: Optional[Iterable[str]] = None) -> Config:
    """Load a YAML config and apply ``key=value`` overrides (dotted keys allowed)."""
    with open(path, "r", encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    cfg = Config(raw)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"override must look like key=value, got: {item}")
        key, _, value = item.partition("=")
        set_by_path(cfg, key.strip(), _coerce(value))
    cfg.setdefault("_config_path", os.path.abspath(path))
    return cfg


def resolve_paths(cfg: Config, keys: Iterable[str]) -> None:
    """Expand ``~`` and env vars for the listed (dotted) keys, in place."""
    for key in keys:
        parts = key.split(".")
        node = cfg
        for part in parts[:-1]:
            node = node.get(part, {})
        if not isinstance(node, Config):
            continue
        if parts[-1] in node and isinstance(node[parts[-1]], str):
            node[parts[-1]] = os.path.expanduser(os.path.expandvars(node[parts[-1]]))
