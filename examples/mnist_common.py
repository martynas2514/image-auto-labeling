"""MNIST-specific helpers for the example runners."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

def load_mnist_datasets(
    data_dir: Path,
    *,
    download: bool,
) -> tuple[Dataset[Any], Dataset[Any]]:
    """Load the MNIST seed and target datasets via ``torchvision``."""
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for this example. Run `uv sync` and then "
            "`uv run python -m examples.mnist_example`."
        ) from exc

    image_transform = transforms.ToTensor()
    seed_dataset = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=download,
        transform=image_transform,
    )
    target_dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=download,
        transform=image_transform,
    )
    return seed_dataset, target_dataset
