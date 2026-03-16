"""Train embedder models and extract features for bootstrap stages."""

from __future__ import annotations

from copy import deepcopy
import logging
from pathlib import Path
from typing import Any, Literal, overload

import numpy as np
import torch
from torch import nn
from torch.optim import Adam, Optimizer
from torch.utils.data import DataLoader
from tqdm import tqdm

logger = logging.getLogger(__name__)

SUPPORTED_OPTIMIZERS = {"adam", "sgd"}
MIN_WEIGHT_SUM = 1e-8


def train_model(
    model: nn.Module,
    train_loader: DataLoader[object],
    val_loader: DataLoader[object],
    device: torch.device,
    max_epochs: int = 50,
    early_stop_patience: int = 5,
    early_stop_min_delta: float = 1e-3,
    cross_entropy_smoothing: float = 0.0,
    learning_rate: float = 1e-3,
    optimizer_name: str = "adam",
) -> nn.Module:
    """Train or fine-tune a model with validation-based early stopping.

    Args:
        model: Model to train.
        train_loader: Loader that yields labeled training batches.
        val_loader: Loader that yields labeled validation batches.
        device: Torch device used for forward and backward passes.
        max_epochs: Maximum number of epochs to run.
        early_stop_patience: Number of unimproved validation epochs to allow
            before stopping.
        early_stop_min_delta: Minimum validation-loss improvement required to
            reset the early-stopping counter.
        cross_entropy_smoothing: Label smoothing factor for the cross-entropy
            loss.
        learning_rate: Optimizer learning rate.
        optimizer_name: Optimizer name. Supported values are ``"adam"`` and
            ``"sgd"``.

    Returns:
        The trained model, restored to the best validation checkpoint observed
        during training.
    """
    # Validate training settings once before constructing the loss and
    # optimizer objects used across all epochs.
    _validate_training_args(
        max_epochs=max_epochs,
        early_stop_patience=early_stop_patience,
        early_stop_min_delta=early_stop_min_delta,
        cross_entropy_smoothing=cross_entropy_smoothing,
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
    )
    criterion = nn.CrossEntropyLoss(
        reduction="none",
        label_smoothing=cross_entropy_smoothing,
    )
    optimizer = _create_optimizer(
        model=model,
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
    )

    # Track the best validation checkpoint so training can stop early without
    # keeping a degraded final epoch.
    model.to(device)
    best_val_loss = float("inf")
    epochs_without_improvement = 0
    best_state_dict = deepcopy(model.state_dict())

    for epoch in range(max_epochs):
        # Each epoch runs one training pass followed by one validation pass on
        # the current model state.
        train_loss, train_acc = _run_supervised_epoch(
            model=model,
            data_loader=train_loader,
            device=device,
            criterion=criterion,
            optimizer=optimizer,
            desc=f"Train epoch {epoch + 1}/{max_epochs}",
        )
        with torch.inference_mode():
            val_loss, val_acc = _run_supervised_epoch(
                model=model,
                data_loader=val_loader,
                device=device,
                criterion=criterion,
                optimizer=None,
                desc=f"Validation epoch {epoch + 1}/{max_epochs}",
            )
        logger.info(
            "Epoch %d train_loss=%.4f train_acc=%.4f val_loss=%.4f val_acc=%.4f",
            epoch + 1,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if (best_val_loss - val_loss) > early_stop_min_delta:
            best_val_loss = val_loss
            best_state_dict = deepcopy(model.state_dict())
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= early_stop_patience:
                logger.info(
                    "Early stopping at epoch %d (best_val_loss=%.4f, patience=%d)",
                    epoch + 1,
                    best_val_loss,
                    early_stop_patience,
                )
                break

    model.load_state_dict(best_state_dict)
    return model


@overload
def extract_embeddings(
    model: nn.Module,
    data_loader: DataLoader[object],
    device: torch.device,
    return_targets: Literal[False] = False,
) -> tuple[np.ndarray, np.ndarray]:
    ...


@overload
def extract_embeddings(
    model: nn.Module,
    data_loader: DataLoader[object],
    device: torch.device,
    return_targets: Literal[True] = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ...


def extract_embeddings(
    model: nn.Module,
    data_loader: DataLoader[object],
    device: torch.device,
    return_targets: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract embeddings and logits for every batch in a data loader.

    Args:
        model: Model used for feature extraction.
        data_loader: Loader that yields image tensors directly or tuple-style
            batches whose first element is an image tensor.
        device: Torch device used for inference.
        return_targets: Whether to also collect and return target labels from
            the loader.

    Returns:
        A tuple containing stacked embeddings and logits for the full loader.
        When ``return_targets`` is true, the tuple also includes stacked target
        labels as the final item.
    """
    # Accumulate batch outputs in inference mode, then stack them into one
    # contiguous array per output type for downstream clustering/evaluation.
    model.eval()
    embeddings: list[np.ndarray] = []
    logits_list: list[np.ndarray] = []
    targets_list: list[np.ndarray] = []

    with torch.inference_mode():
        for batch in tqdm(data_loader, desc="Extract embeddings"):
            images = _extract_images(batch).to(device)
            batch_embeddings, batch_logits = _forward_embeddings_and_logits(
                model,
                images,
            )
            embeddings.append(batch_embeddings.cpu().numpy())
            logits_list.append(batch_logits.cpu().numpy())
            if return_targets:
                targets = _extract_labels(batch)
                targets_list.append(targets.cpu().numpy().reshape(-1))

    embeddings_array = np.vstack(embeddings)
    logits_array = np.vstack(logits_list)
    if return_targets:
        targets_array = np.concatenate(targets_list, axis=0)
        return embeddings_array, logits_array, targets_array
    return embeddings_array, logits_array


def save_model_checkpoint(model: nn.Module, path: Path) -> None:
    """Save model weights to disk.

    Args:
        model: Model whose parameters should be serialized.
        path: Output path for the checkpoint file. Parent directories are
            created automatically when missing.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), path)


def _run_supervised_epoch(
    model: nn.Module,
    data_loader: DataLoader[object],
    device: torch.device,
    criterion: nn.Module,
    optimizer: Optimizer | None = None,
    desc: str = "Train",
) -> tuple[float, float]:
    """Run one supervised epoch and return weighted loss and accuracy.

    Args:
        model: Model to train or evaluate.
        data_loader: Loader that yields supervised batches.
        device: Torch device used for inference and optional training.
        criterion: Loss function that returns one loss value per sample.
        optimizer: Optimizer to step after each batch. When ``None``, the epoch
            runs in evaluation mode.
        desc: Progress-bar label.

    Returns:
        A pair of weighted epoch metrics: ``(loss, accuracy)``.

    Raises:
        ValueError: If the loader is empty or the loss shape is invalid.
        TypeError: If the criterion does not return a tensor.
    """
    if len(data_loader) == 0:
        raise ValueError("data_loader must contain at least one batch")

    # The same helper handles training and evaluation by toggling optimizer
    # presence and gradient tracking.
    is_train = optimizer is not None
    model.train(mode=is_train)

    weighted_loss_sum = 0.0
    weighted_correct_sum = 0.0
    total_weight = 0.0
    progress = tqdm(data_loader, desc=desc)
    for batch in progress:
        # Normalize the batch format to `(images, labels, weights)` so the loop
        # works for both seed-only and pseudo-labeled loaders.
        images, labels, weights = _extract_supervised_batch(batch)
        images = images.to(device)
        labels = labels.to(device)
        weights = weights.to(device)

        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(is_train):
            _, logits = _forward_embeddings_and_logits(model, images)
            per_sample_loss = criterion(logits, labels)
            if not isinstance(per_sample_loss, torch.Tensor):
                raise TypeError("criterion must return a torch.Tensor")
            if per_sample_loss.ndim != 1:
                raise ValueError(
                    "criterion must return per-sample loss with shape [batch_size]"
                )

            # Weight losses by per-sample confidence so pseudo-label training
            # can down-weight uncertain examples.
            denom = torch.clamp(weights.sum(), min=MIN_WEIGHT_SUM)
            loss = (per_sample_loss * weights).sum() / denom
            if optimizer is not None:
                loss.backward()
                optimizer.step()

        weighted_loss_sum += (per_sample_loss * weights).sum().item()
        predictions = logits.argmax(dim=1)
        weighted_correct_sum += (
            (predictions == labels).to(torch.float32) * weights
        ).sum().item()
        total_weight += weights.sum().item()
        progress.set_postfix(
            loss=weighted_loss_sum / max(total_weight, MIN_WEIGHT_SUM),
            acc=weighted_correct_sum / max(total_weight, MIN_WEIGHT_SUM),
        )

    return (
        weighted_loss_sum / max(total_weight, MIN_WEIGHT_SUM),
        weighted_correct_sum / max(total_weight, MIN_WEIGHT_SUM),
    )


def _validate_training_args(
    *,
    max_epochs: int,
    early_stop_patience: int,
    early_stop_min_delta: float,
    cross_entropy_smoothing: float,
    learning_rate: float,
    optimizer_name: str,
) -> None:
    """Validate user-facing training hyperparameters."""
    if max_epochs < 1:
        raise ValueError("max_epochs must be >= 1")
    if early_stop_patience < 1:
        raise ValueError("early_stop_patience must be >= 1")
    if early_stop_min_delta < 0:
        raise ValueError("early_stop_min_delta must be >= 0")
    if learning_rate <= 0:
        raise ValueError("learning_rate must be > 0")
    if not 0 <= cross_entropy_smoothing <= 1:
        raise ValueError("cross_entropy_smoothing must be between 0 and 1")
    if optimizer_name.lower() not in SUPPORTED_OPTIMIZERS:
        supported = ", ".join(sorted(SUPPORTED_OPTIMIZERS))
        raise ValueError(f"optimizer_name must be one of: {supported}")


def _create_optimizer(
    *,
    model: nn.Module,
    learning_rate: float,
    optimizer_name: str,
) -> Optimizer:
    """Create the requested optimizer for a model."""
    normalized_name = optimizer_name.lower()
    if normalized_name == "adam":
        return Adam(model.parameters(), lr=learning_rate)
    return torch.optim.SGD(model.parameters(), lr=learning_rate, momentum=0.9)


def _forward_embeddings_and_logits(
    model: nn.Module,
    images: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run a forward pass and normalize output to ``(embeddings, logits)``.

    Args:
        model: Model that returns either logits only or an
            ``(embeddings, logits)`` tuple.
        images: Batch of input images.

    Returns:
        A pair containing embeddings and logits.

    Raises:
        TypeError: If the model output does not match a supported format.
    """
    # Prefer models that explicitly return embeddings and logits, but fall back
    # to using logits as embeddings for classifier-only models.
    output: Any = model(images)
    if isinstance(output, tuple) and len(output) == 2:
        embeddings, logits = output
        if isinstance(embeddings, torch.Tensor) and isinstance(logits, torch.Tensor):
            return embeddings, logits
        raise TypeError("Model tuple output must contain torch.Tensor values")

    if isinstance(output, torch.Tensor):
        return output, output

    raise TypeError(
        "Model output must be torch.Tensor logits or (embeddings, logits) tuple"
    )


def _extract_images(batch: object) -> torch.Tensor:
    """Extract the image tensor from a loader batch.

    Args:
        batch: Batch object returned by a data loader.

    Returns:
        The image tensor for the batch.

    Raises:
        TypeError: If the batch does not contain a tensor in the image slot.
    """
    # Support both raw image tensor batches and tuple-style loader batches
    # where images are stored in the first element.
    images: object
    if isinstance(batch, (list, tuple)):
        images = batch[0]
    else:
        images = batch

    if not isinstance(images, torch.Tensor):
        raise TypeError(
            f"Expected batch images to be torch.Tensor, got {type(images).__name__}"
        )
    return images


def _extract_labels(batch: object) -> torch.Tensor:
    """Extract the label tensor from a tuple-style batch.

    Args:
        batch: Batch object returned by a data loader.

    Returns:
        The label tensor converted to ``torch.long``.

    Raises:
        TypeError: If the batch is not tuple-like or does not contain a tensor
            label field.
    """
    # Accept the same tuple-style batch formats used elsewhere in the training
    # and embedding-extraction code paths.
    if not isinstance(batch, (list, tuple)):
        raise TypeError(
            "Expected batch as tuple/list to extract labels, got "
            f"{type(batch).__name__}"
        )
    if len(batch) < 2:
        raise TypeError(
            "Expected batch with at least 2 values (x, y) to extract labels"
        )

    labels = batch[1]
    if not isinstance(labels, torch.Tensor):
        raise TypeError(
            f"Expected batch labels to be torch.Tensor, got {type(labels).__name__}"
        )
    return labels.long()


def _extract_supervised_batch(
    batch: object,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Extract ``(images, labels, weights)`` from supervised batch formats.

    Args:
        batch: Batch object returned by a supervised data loader.

    Returns:
        A normalized ``(images, labels, weights)`` tuple where labels are
        ``torch.long`` and weights are ``torch.float32``.

    Raises:
        TypeError: If the batch shape or tensor fields are invalid.
        ValueError: If weights have the wrong length or contain negatives.
    """
    # Default missing sample weights to 1.0 so seed-only batches and
    # pseudo-labeled batches share one training loop.
    if not isinstance(batch, (list, tuple)):
        raise TypeError(
            "Expected supervised batch as tuple/list, got "
            f"{type(batch).__name__}"
        )

    if len(batch) < 2:
        raise TypeError(
            "Expected supervised batch with at least 2 values (x, y), got "
            f"{len(batch)}"
        )

    images = batch[0]
    labels = batch[1]
    if not isinstance(images, torch.Tensor):
        raise TypeError(
            f"Expected batch images to be torch.Tensor, got {type(images).__name__}"
        )
    if not isinstance(labels, torch.Tensor):
        raise TypeError(
            f"Expected batch labels to be torch.Tensor, got {type(labels).__name__}"
        )

    weights: object
    if len(batch) >= 3:
        weights = batch[2]
    else:
        weights = torch.ones(images.size(0), dtype=torch.float32)

    weights_tensor = torch.as_tensor(weights, dtype=torch.float32).reshape(-1)
    if weights_tensor.numel() != labels.numel():
        raise ValueError(
            "weights length must match labels length in supervised batch"
        )
    if torch.any(weights_tensor < 0):
        raise ValueError("weights must be non-negative")
    return images, labels.long(), weights_tensor
