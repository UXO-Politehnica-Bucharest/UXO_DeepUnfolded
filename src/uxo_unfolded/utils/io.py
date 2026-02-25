"""Filesystem and serialization utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch


def ensure_dir(path: str | Path) -> Path:
    """Create a directory (and parents) if it does not exist, return its Path."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(path: str | Path, payload: dict[str, Any]) -> None:
    """Write a dictionary to a JSON file with indent=2."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def save_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    """Write a list of dicts as newline-delimited JSON (JSONL)."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")


def save_npz(path: str | Path, **arrays: np.ndarray) -> None:
    """Save NumPy arrays to a compressed .npz archive."""
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)


def load_torch_checkpoint(
    path: str | Path,
    map_location: torch.device | str | None = None,
) -> Any:
    """Load a trusted local checkpoint across PyTorch versions."""
    load_kwargs: dict[str, Any] = {}
    if map_location is not None:
        load_kwargs["map_location"] = map_location

    try:
        return torch.load(path, weights_only=False, **load_kwargs)
    except TypeError:
        return torch.load(path, **load_kwargs)
