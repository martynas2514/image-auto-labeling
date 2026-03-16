from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for deterministic-ish behavior."""
    # Seed Python, NumPy, and Torch so repeated runs are as reproducible as the
    # underlying libraries allow.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def ensure_output_dirs(base_dir: Path = Path("outputs")) -> dict[str, Path]:
    """Create output directories and return their paths."""
    # Centralize output directory creation so every pipeline stage writes into
    # the same predictable folder structure.
    paths = {
        "base": base_dir,
        "models": base_dir / "models",
        "labels": base_dir / "labels",
        "metrics": base_dir / "metrics",
        "figures": base_dir / "figures",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def save_json(payload: dict[str, Any], path: Path) -> None:
    """Save a JSON payload to disk."""
    # Create parent directories on demand so callers only need to specify the
    # desired output file path.
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        json.dump(payload, file, indent=2, sort_keys=True)
