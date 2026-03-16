"""Provide dataset helpers for seed and pseudo-label training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Protocol, TypeAlias, cast

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset

Sample: TypeAlias = tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]
TensorTransform: TypeAlias = Callable[[torch.Tensor], torch.Tensor]



class PseudoLabelDataModule:
    """Manage seed, validation, inference, and joint pseudo-label loaders.

    Train-time image transforms are applied only where they are useful:
    ``train_transform`` affects the seed-only training loader, and
    ``joint_transform`` affects the joint seed-plus-pseudo-label loader.
    Validation, inference, and seed-embedding loaders remain untransformed.

    Args:
        seed_dataset: Labeled seed dataset.
        inference_dataset: Target dataset used for pseudo-label inference.
        val_ratio: Fraction of the seed dataset reserved for validation.
        batch_size: Batch size for all loaders.
        seed: Random seed used for the train/validation split.
        num_workers: Number of worker processes for each loader.
        train_transform: Optional transform applied to seed-only training data.
        joint_transform: Optional transform applied to the joint training data.
            When omitted, ``train_transform`` is reused.
    """

    def __init__(
        self,
        seed_dataset: Dataset[Any],
        inference_dataset: Dataset[Any],
        val_ratio: float = 0.2,
        batch_size: int = 64,
        seed: int = 42,
        num_workers: int = 0,
        train_transform: TensorTransform | None = None,
        joint_transform: TensorTransform | None = None,
    ) -> None:
        # Make the dataset contract explicit for the type checker before using
        # `len(...)` and integer indexing on generic PyTorch datasets.
        sized_seed_dataset = cast(IndexableDataset, seed_dataset)
        sized_inference_dataset = cast(IndexableDataset, inference_dataset)

        if len(sized_seed_dataset) < 2:
            raise ValueError("seed_dataset must contain at least 2 samples")
        if not (0 < val_ratio < 1):
            raise ValueError("val_ratio must be between 0 and 1")
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if num_workers < 0:
            raise ValueError("num_workers must be >= 0")

        self.batch_size = batch_size
        self.num_workers = num_workers
        self.train_transform = train_transform
        self.joint_transform = (
            joint_transform if joint_transform is not None else train_transform
        )

        # Wrap both source datasets so every downstream loader sees a uniform
        # `(image, label, weight, global_idx)` sample structure.
        self.seed_dataset = IndexedDataset(seed_dataset)
        self.inference_dataset = IndexedDataset(
            inference_dataset,
            labels=np.full(len(sized_inference_dataset), -1, dtype=np.int64),
            idx_offset=len(sized_seed_dataset),
        )

        # Split only the labeled seed set into train/validation partitions.
        # The target set stays untouched and unlabeled at this point.
        train_indices, val_indices = _split_train_val_indices(
            dataset_size=len(sized_seed_dataset),
            val_ratio=val_ratio,
            seed=seed,
        )
        self.seed_train_dataset = Subset(self.seed_dataset, train_indices)
        self.seed_val_dataset = Subset(self.seed_dataset, val_indices)
        self.pseudo_dataset: IndexedDataset | None = None

    def train_dataloader(self, shuffle: bool = True) -> DataLoader[Sample]:
        """Return the seed-only training loader."""
        train_dataset = self._maybe_apply_transform(
            self.seed_train_dataset,
            self.train_transform,
        )
        return self._create_dataloader(train_dataset, shuffle=shuffle)

    def val_dataloader(self) -> DataLoader[Sample]:
        """Return the seed-only validation loader."""
        return self._create_dataloader(self.seed_val_dataset, shuffle=False)

    def seed_embedding_dataloader(self) -> DataLoader[Sample]:
        """Return the full seed loader used for embedding extraction."""
        return self._create_dataloader(self.seed_dataset, shuffle=False)

    def inference_dataloader(self) -> DataLoader[Sample]:
        """Return the target loader used for inference and embedding extraction."""
        return self._create_dataloader(self.inference_dataset, shuffle=False)

    def set_pseudo_labels(
        self,
        labels: np.ndarray | torch.Tensor,
        weights: np.ndarray | torch.Tensor | None = None,
    ) -> None:
        """Attach pseudo-labels and optional weights to the inference dataset.

        Args:
            labels: Pseudo-label array for the full inference dataset.
            weights: Optional confidence weights for the pseudo-labels.

        Raises:
            ValueError: If ``labels`` does not match the inference dataset size.
        """
        # Re-wrap the original target dataset with the latest pseudo-labels so
        # bootstrap training can consume it like ordinary labeled data.
        if len(labels) != len(self.inference_dataset):
            raise ValueError("pseudo labels length must match inference dataset length")

        self.pseudo_dataset = IndexedDataset(
            self.inference_dataset.base_dataset,
            labels=labels,
            weights=weights,
            idx_offset=len(self.seed_dataset),
        )

    def joint_dataloader(
        self,
        shuffle: bool = True,
        seed_train_mask: np.ndarray | torch.Tensor | None = None,
        pseudo_mask: np.ndarray | torch.Tensor | None = None,
    ) -> DataLoader[Sample]:
        """Return a loader over seed-training and pseudo-labeled samples.

        Args:
            shuffle: Whether to shuffle the concatenated dataset.
            seed_train_mask: Optional mask for the seed training subset.
            pseudo_mask: Optional mask for the pseudo-labeled inference subset.

        Raises:
            ValueError: If pseudo-labels have not been set yet.
        """
        if self.pseudo_dataset is None:
            raise ValueError("Call set_pseudo_labels(...) first.")

        # Filter seed and pseudo-labeled subsets independently, then
        # concatenate them into the joint bootstrap training dataset.
        seed_train_dataset = self._maybe_apply_mask(
            self.seed_train_dataset,
            seed_train_mask,
            mask_name="seed_train_mask",
        )
        pseudo_dataset = self._maybe_apply_mask(
            self.pseudo_dataset,
            pseudo_mask,
            mask_name="pseudo_mask",
        )
        joint_dataset: Dataset[Sample] = ConcatDataset(
            [seed_train_dataset, pseudo_dataset]
        )
        joint_dataset = self._maybe_apply_transform(
            joint_dataset,
            self.joint_transform,
        )
        return self._create_dataloader(joint_dataset, shuffle=shuffle)

    def _create_dataloader(
        self,
        dataset: Dataset[Sample],
        *,
        shuffle: bool,
    ) -> DataLoader[Sample]:
        """Build a dataloader with the module's shared settings."""
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            num_workers=self.num_workers,
        )

    def _maybe_apply_transform(
        self,
        dataset: Dataset[Sample],
        image_transform: TensorTransform | None,
    ) -> Dataset[Sample]:
        """Wrap a dataset with an optional image transform."""
        if image_transform is None:
            return dataset
        return TransformedSampleDataset(dataset, image_transform)

    def _maybe_apply_mask(
        self,
        dataset: Dataset[Sample],
        mask: np.ndarray | torch.Tensor | None,
        mask_name: str,
    ) -> Dataset[Sample]:
        """Filter a dataset with an optional boolean mask."""
        if mask is None:
            return dataset

        # Normalize the mask once before converting it into a Subset wrapper.
        sized_dataset = cast(_SampleDataset, dataset)
        mask_array = np.asarray(mask, dtype=bool).reshape(-1)
        if mask_array.shape[0] != len(sized_dataset):
            raise ValueError(f"{mask_name} length must match dataset length")

        selected_indices = np.flatnonzero(mask_array).tolist()
        return Subset(dataset, selected_indices)


class TensorFileDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Load tensor samples from a ``.npz`` or ``.pt``/``.pth`` file.

    Supported file payloads:
    - ``.npz`` files with ``images`` and optional ``labels`` arrays
    - ``.pt`` or ``.pth`` files containing a dict with ``images`` and optional
      ``labels`` entries

    Images are converted to ``float32`` tensors. Labels are converted to
    ``int64`` tensors. When labels are missing, they default to ``-1`` for
    every sample.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(f"Dataset file not found: {self.path}")

        # Accept either compressed NumPy archives or Torch checkpoint-style
        # dictionaries so exported datasets can be reloaded without conversion.
        if self.path.suffix == ".npz":
            with np.load(self.path) as payload:
                if "images" not in payload:
                    raise ValueError(f"{self.path} must contain an 'images' array")
                images = payload["images"]
                labels = payload["labels"] if "labels" in payload else None
        elif self.path.suffix in {".pt", ".pth"}:
            try:
                payload = torch.load(
                    self.path,
                    map_location="cpu",
                    weights_only=False,
                )
            except TypeError:
                payload = torch.load(self.path, map_location="cpu")
            if not isinstance(payload, dict) or "images" not in payload:
                raise ValueError(
                    f"{self.path} must contain a dict with an 'images' entry"
                )
            images = payload["images"]
            labels = payload.get("labels")
        else:
            raise ValueError(
                f"Unsupported dataset file format: {self.path.suffix or '<none>'}"
            )

        self.images = torch.as_tensor(images, dtype=torch.float32)
        if self.images.ndim < 2:
            raise ValueError("images must have at least 2 dimensions")

        dataset_size = int(self.images.shape[0])
        if labels is None:
            self.labels = torch.full((dataset_size,), -1, dtype=torch.long)
        else:
            self.labels = torch.as_tensor(labels, dtype=torch.long).reshape(-1)
            if self.labels.shape[0] != dataset_size:
                raise ValueError("labels length must match number of images")

    def __len__(self) -> int:
        """Return the dataset length."""
        return int(self.images.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return one ``(image, label)`` sample."""
        return self.images[idx], self.labels[idx]


class IndexedDataset(Dataset[Sample]):
    """Wrap a labeled dataset and always return ``(image, label, weight, idx)``.

    Args:
        base_dataset: Dataset that yields labeled samples.
        labels: Optional replacement labels. When omitted, labels from the base
            dataset are used.
        weights: Optional per-sample weights. When omitted, all weights default
            to ``1.0``.
        idx_offset: Offset added to each sample index in the returned tuple.
    """

    def __init__(
        self,
        base_dataset: Dataset[Any],
        labels: np.ndarray | torch.Tensor | None = None,
        weights: np.ndarray | torch.Tensor | None = None,
        idx_offset: int = 0,
    ) -> None:
        self.base_dataset = base_dataset
        self.idx_offset = idx_offset

        # Keep labels and weights aligned with the wrapped dataset so seed and
        # pseudo-labeled samples can be handled through the same API.
        sized_base_dataset = cast(IndexableDataset, base_dataset)
        dataset_size = len(sized_base_dataset)
        self.labels = (
            None if labels is None else torch.as_tensor(labels, dtype=torch.long)
        )
        self.weights = (
            torch.ones(dataset_size, dtype=torch.float32)
            if weights is None
            else torch.as_tensor(weights, dtype=torch.float32)
        )

        if self.labels is not None and len(self.labels) != dataset_size:
            raise ValueError("labels length must match dataset length")
        if len(self.weights) != dataset_size:
            raise ValueError("weights length must match dataset length")

    def __len__(self) -> int:
        """Return the dataset length."""
        sized_base_dataset = cast(IndexableDataset, self.base_dataset)
        return len(sized_base_dataset)

    def __getitem__(self, idx: int) -> Sample:
        """Return one sample as ``(image, label, weight, global_idx)``."""
        image, label = _extract_base_sample(self.base_dataset[idx])

        if self.labels is not None:
            label = self.labels[idx]
        else:
            label = torch.as_tensor(label, dtype=torch.long)

        weight = self.weights[idx]
        global_idx = idx + self.idx_offset
        return image, label, weight, global_idx


class TransformedSampleDataset(Dataset[Sample]):
    """Apply an image transform to a dataset that already yields ``Sample`` tuples.

    Args:
        base_dataset: Dataset that yields ``(image, label, weight, idx)`` tuples.
        image_transform: Transform applied only to the image tensor.
    """

    def __init__(
        self,
        base_dataset: Dataset[Sample],
        image_transform: TensorTransform,
    ) -> None:
        self.base_dataset = base_dataset
        self.image_transform = image_transform

    def __len__(self) -> int:
        """Return the dataset length."""
        sized_base_dataset = cast(_SampleDataset, self.base_dataset)
        return len(sized_base_dataset)

    def __getitem__(self, idx: int) -> Sample:
        """Return the transformed sample at ``idx``."""
        image, label, weight, global_idx = self.base_dataset[idx]
        transformed_image = self.image_transform(image)
        if not isinstance(transformed_image, torch.Tensor):
            raise TypeError("image_transform must return a torch.Tensor")
        return transformed_image, label, weight, global_idx


def _extract_base_sample(sample: Any) -> tuple[torch.Tensor, Any]:
    """Normalize a base dataset sample to ``(image, label)``.

    Args:
        sample: Sample produced by the wrapped base dataset.

    Returns:
        The sample's image tensor and label value.

    Raises:
        TypeError: If the dataset sample is not a tuple-like pair or the image
            is not a tensor.
    """
    # Normalize the broad range of dataset sample formats to the `(image, label)`
    # pair expected by `IndexedDataset`.
    if not isinstance(sample, (list, tuple)) or len(sample) < 2:
        raise TypeError(
            "base dataset samples must be tuple-like and contain at least "
            "(image, label)"
        )

    image = sample[0]
    label = sample[1]
    if not isinstance(image, torch.Tensor):
        raise TypeError(
            f"Expected dataset image to be torch.Tensor, got {type(image).__name__}"
        )
    return image, label


def _split_train_val_indices(
    *,
    dataset_size: int,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Split seed indices into train and validation partitions.

    The validation split is clamped so that both partitions remain non-empty.
    """
    # Shuffle plain integer indices once so the split is reproducible without
    # mutating the underlying dataset order.
    indices = np.arange(dataset_size)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)

    val_size = int(round(dataset_size * val_ratio))
    val_size = min(max(1, val_size), dataset_size - 1)
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()
    return train_indices, val_indices


# Protocols only used for type checking the dataset operations in the data module.

class IndexableDataset(Protocol):
    """Describe the dataset operations used by the data module."""

    def __len__(self) -> int:
        """Return the dataset length."""
        ...

    def __getitem__(self, index: int) -> Any:
        """Return one sample by index."""
        ...


class _SampleDataset(Protocol):
    """Describe datasets that yield normalized training samples."""

    def __len__(self) -> int:
        """Return the dataset length."""
        ...

    def __getitem__(self, index: int) -> Sample:
        """Return one normalized sample by index."""
        ...

