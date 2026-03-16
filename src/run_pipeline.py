"""Run the generic bootstrap pipeline and save labels, diagnostics, and outputs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import importlib
import logging
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.bootstrap import run_iterative_bootstrap
from src.data import IndexableDataset, PseudoLabelDataModule, TensorFileDataset
from src.evaluation import (
    classification_report_text,
    compute_metrics,
    save_confusion_matrix_figure,
    save_embedding_visualization,
)
from src.model import create_model
from src.pseudo_label import generate_pseudo_labels
from src.train_embedder import extract_embeddings, save_model_checkpoint, train_model
from src.utils import ensure_output_dirs, save_json, set_seed

LOGGER = logging.getLogger(__name__)


class ModelFactory(Protocol):
    """Protocol for custom model factories accepted by the pipeline."""

    def __call__(
        self,
        *,
        num_classes: int,
        sample_shape: tuple[int, ...],
    ) -> nn.Module:
        """Build a model that returns ``(embeddings, logits)`` from ``forward``."""


@dataclass(frozen=True)
class PipelineConfig:
    """Store runtime configuration for the bootstrap pipeline.

    The pipeline accepts exactly one dataset source:

    - in-memory datasets via ``seed_dataset`` and ``target_dataset``
    - file-backed datasets via ``seed_dataset_path`` and ``target_dataset_path``

    Seed datasets must yield labeled ``(image, label)`` samples. Target
    datasets may provide labels for evaluation, but they are optional.
    """

    data_dir: Path = Path("./data")
    output_dir: Path = Path("./outputs")
    seed_dataset: Dataset[Any] | None = None
    target_dataset: Dataset[Any] | None = None
    seed_dataset_path: Path | None = None
    target_dataset_path: Path | None = None
    batch_size: int = 256
    max_epochs: int = 50
    early_stop_patience: int = 5
    early_stop_min_delta: float = 1e-3
    cross_entropy_smoothing: float = 0.0
    learning_rate: float = 1e-3
    optimizer_name: str = "adam"
    val_ratio: float = 0.2
    num_workers: int = 0
    device: str | None = None
    seed: int = 42
    num_classes: int | None = None
    model_factory_path: str | None = None
    iterative_bootstrap: bool = False
    bootstrap_iterations: int = 10
    pseudo_mask_threshold: float = 0.9
    correction_threshold: float = 0.9
    knn_k: int = 10
    knn_min_vote_ratio: float = 0.7
    use_knn_agreement: bool = True
    manual_review_threshold: float = 0.98
    bootstrap_epochs: int = 4
    bootstrap_patience: int = 1
    bootstrap_min_delta: float = 1e-3
    bootstrap_lr: float = 5e-4
    bootstrap_optimizer: str = "SGD"

    def __post_init__(self) -> None:
        """Validate scalar settings and dataset-source configuration."""
        has_dataset_objects = (
            self.seed_dataset is not None and self.target_dataset is not None
        )
        has_dataset_paths = (
            self.seed_dataset_path is not None and self.target_dataset_path is not None
        )

        if self.batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if self.max_epochs < 1:
            raise ValueError("max_epochs must be >= 1")
        if self.early_stop_patience < 1:
            raise ValueError("early_stop_patience must be >= 1")
        if self.early_stop_min_delta < 0:
            raise ValueError("early_stop_min_delta must be >= 0")
        if not 0 <= self.cross_entropy_smoothing <= 1:
            raise ValueError("cross_entropy_smoothing must be between 0 and 1")
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be > 0")
        if not (0 < self.val_ratio < 1):
            raise ValueError("val_ratio must be between 0 and 1")
        if self.num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if self.device is not None:
            try:
                torch.device(self.device)
            except (TypeError, RuntimeError, ValueError) as exc:
                raise ValueError(f"Invalid device string: {self.device}") from exc
        if self.num_classes is not None and self.num_classes < 1:
            raise ValueError("num_classes must be >= 1")
        if self.model_factory_path is not None and ":" not in self.model_factory_path:
            raise ValueError(
                "model_factory_path must use the 'module.path:callable_name' format"
            )
        if self.bootstrap_iterations < 1:
            raise ValueError("bootstrap_iterations must be >= 1")
        if not 0 <= self.pseudo_mask_threshold <= 1:
            raise ValueError("pseudo_mask_threshold must be between 0 and 1")
        if not 0 <= self.correction_threshold <= 1:
            raise ValueError("correction_threshold must be between 0 and 1")
        if self.knn_k < 1:
            raise ValueError("knn_k must be >= 1")
        if not 0 <= self.knn_min_vote_ratio <= 1:
            raise ValueError("knn_min_vote_ratio must be between 0 and 1")
        if not 0 <= self.manual_review_threshold <= 1:
            raise ValueError("manual_review_threshold must be between 0 and 1")
        if self.bootstrap_epochs < 1:
            raise ValueError("bootstrap_epochs must be >= 1")
        if self.bootstrap_patience < 1:
            raise ValueError("bootstrap_patience must be >= 1")
        if self.bootstrap_min_delta < 0:
            raise ValueError("bootstrap_min_delta must be >= 0")
        if self.bootstrap_lr <= 0:
            raise ValueError("bootstrap_lr must be > 0")
        if (self.seed_dataset is None) != (self.target_dataset is None):
            raise ValueError("seed_dataset and target_dataset must be provided together")
        if (self.seed_dataset_path is None) != (self.target_dataset_path is None):
            raise ValueError(
                "seed_dataset_path and target_dataset_path must be provided together"
            )
        if has_dataset_objects == has_dataset_paths:
            raise ValueError(
                "Provide exactly one dataset source: dataset objects or dataset paths"
            )

    def load_datasets(self) -> tuple[Dataset[Any], Dataset[Any]]:
        """Load and return the configured seed and target datasets."""
        if self.seed_dataset is not None and self.target_dataset is not None:
            return self.seed_dataset, self.target_dataset
        assert self.seed_dataset_path is not None
        assert self.target_dataset_path is not None
        return (
            TensorFileDataset(self.seed_dataset_path),
            TensorFileDataset(self.target_dataset_path),
        )

    def to_diagnostics_config(self) -> dict[str, object]:
        """Return a JSON-safe config payload for saved diagnostics."""
        serialized_config = {
            field.name: getattr(self, field.name)
            for field in fields(self)
            if field.name
            not in {
                "data_dir",
                "output_dir",
                "seed_dataset",
                "target_dataset",
                "seed_dataset_path",
                "target_dataset_path",
            }
        }
        return {
            "data_dir": str(self.data_dir),
            "output_dir": str(self.output_dir),
            "seed_dataset_path": (
                None if self.seed_dataset_path is None else str(self.seed_dataset_path)
            ),
            "target_dataset_path": (
                None
                if self.target_dataset_path is None
                else str(self.target_dataset_path)
            ),
            **serialized_config,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Store the main outputs produced by the bootstrap pipeline."""

    model: nn.Module
    model_checkpoint_path: Path
    initial_labels: np.ndarray
    initial_confidences: np.ndarray
    final_labels: np.ndarray
    final_confidences: np.ndarray
    changed_mask: np.ndarray
    output_dirs: dict[str, Path]
    target_ground_truth_available: bool = False


def parse_args() -> PipelineConfig:
    """Parse CLI arguments and build a validated pipeline config."""
    parser = argparse.ArgumentParser(description="Generic image bootstrapping pipeline")
    parser.add_argument("--data-dir", type=Path, default=Path("./data"))
    parser.add_argument("--output-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--seed-dataset-path", type=Path, default=None)
    parser.add_argument("--target-dataset-path", type=Path, default=None)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=50)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--early-stop-min-delta", type=float, default=1e-3)
    parser.add_argument("--cross-entropy-smoothing", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--optimizer-name", type=str, default="adam")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-classes", type=int, default=None)
    parser.add_argument("--model-factory-path", type=str, default=None)
    parser.add_argument("--iterative-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-iterations", type=int, default=10)
    parser.add_argument("--pseudo-mask-threshold", type=float, default=0.9)
    parser.add_argument("--correction-threshold", type=float, default=0.9)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--knn-min-vote-ratio", type=float, default=0.7)
    parser.add_argument(
        "--use-knn-agreement",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--manual-review-threshold", type=float, default=0.98)
    parser.add_argument("--bootstrap-epochs", type=int, default=4)
    parser.add_argument("--bootstrap-patience", type=int, default=1)
    parser.add_argument("--bootstrap-min-delta", type=float, default=1e-3)
    parser.add_argument("--bootstrap-lr", type=float, default=5e-4)
    parser.add_argument("--bootstrap-optimizer", type=str, default="SGD")
    args = parser.parse_args()

    return PipelineConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed_dataset_path=args.seed_dataset_path,
        target_dataset_path=args.target_dataset_path,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        early_stop_patience=args.early_stop_patience,
        early_stop_min_delta=args.early_stop_min_delta,
        cross_entropy_smoothing=args.cross_entropy_smoothing,
        learning_rate=args.learning_rate,
        optimizer_name=args.optimizer_name,
        val_ratio=args.val_ratio,
        num_workers=args.num_workers,
        device=args.device,
        seed=args.seed,
        num_classes=args.num_classes,
        model_factory_path=args.model_factory_path,
        iterative_bootstrap=args.iterative_bootstrap,
        bootstrap_iterations=args.bootstrap_iterations,
        pseudo_mask_threshold=args.pseudo_mask_threshold,
        correction_threshold=args.correction_threshold,
        knn_k=args.knn_k,
        knn_min_vote_ratio=args.knn_min_vote_ratio,
        use_knn_agreement=args.use_knn_agreement,
        manual_review_threshold=args.manual_review_threshold,
        bootstrap_epochs=args.bootstrap_epochs,
        bootstrap_patience=args.bootstrap_patience,
        bootstrap_min_delta=args.bootstrap_min_delta,
        bootstrap_lr=args.bootstrap_lr,
        bootstrap_optimizer=args.bootstrap_optimizer,
    )


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Run the end-to-end bootstrap pipeline.

    Args:
        config:
            Validated runtime configuration for the pipeline.

    Returns:
        A ``PipelineResult`` containing the final model and saved outputs.
    """
    set_seed(config.seed)
    output_dirs = ensure_output_dirs(config.output_dir)
    device = _resolve_runtime_device(config.device)
    LOGGER.info("Using device: %s", device)

    seed_dataset_raw, target_dataset_raw = config.load_datasets()
    seed_dataset = cast(IndexableDataset, seed_dataset_raw)
    target_dataset = cast(IndexableDataset, target_dataset_raw)

    seed_original_labels = _extract_required_labels(seed_dataset, dataset_name="seed")
    seed_encoded_labels, class_labels = _encode_class_labels(seed_original_labels)
    num_classes = int(class_labels.shape[0])
    if config.num_classes is not None and config.num_classes != num_classes:
        raise ValueError(
            "num_classes must match the number of unique seed labels in the dataset"
        )

    sample_shape = _infer_sample_shape(seed_dataset)
    encoded_seed_dataset = EncodedLabelDataset(
        base_dataset=seed_dataset_raw,
        encoded_labels=seed_encoded_labels,
    )
    data_module = PseudoLabelDataModule(
        seed_dataset=encoded_seed_dataset,
        inference_dataset=target_dataset_raw,
        val_ratio=config.val_ratio,
        batch_size=config.batch_size,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    model = _create_pipeline_model(
        config=config,
        num_classes=num_classes,
        sample_shape=sample_shape,
    )
    model = train_model(
        model=model,
        train_loader=data_module.train_dataloader(),
        val_loader=data_module.val_dataloader(),
        device=device,
        max_epochs=config.max_epochs,
        early_stop_patience=config.early_stop_patience,
        early_stop_min_delta=config.early_stop_min_delta,
        cross_entropy_smoothing=config.cross_entropy_smoothing,
        learning_rate=config.learning_rate,
        optimizer_name=config.optimizer_name,
    )

    seed_embeddings, _ = extract_embeddings(
        model,
        data_module.seed_embedding_dataloader(),
        device,
    )
    target_embeddings, _ = extract_embeddings(
        model,
        data_module.inference_dataloader(),
        device,
    )

    pseudo_result = generate_pseudo_labels(
        seed_embeddings=seed_embeddings,
        target_embeddings=target_embeddings,
        seed_labels=seed_encoded_labels,
        num_clusters=num_classes,
        random_state=config.seed,
    )

    initial_labels = _decode_class_labels(pseudo_result.hard_labels, class_labels)
    save_embedding_visualization(
        target_embeddings,
        initial_labels,
        output_dirs["figures"] / "initial_target_labels_umap.png",
        title="Target Embeddings (Initial Pseudo-Labels)",
        legend_title="Class",
    )

    final_model = model
    final_target_embeddings = target_embeddings
    final_labels_encoded = pseudo_result.hard_labels
    final_confidences = pseudo_result.confidences
    changed_mask = np.zeros_like(final_labels_encoded, dtype=bool)
    final_diagnostics: dict[str, object] = {
        "mode": "initial_clustering",
        "changed_labels": 0,
        "changed_ratio": 0.0,
    }

    if config.iterative_bootstrap:
        data_module.set_pseudo_labels(
            pseudo_result.hard_labels,
            pseudo_result.confidences,
        )
        bootstrap_result = run_iterative_bootstrap(
            dm=data_module,
            seed_model=model,
            device=device,
            max_iterations=config.bootstrap_iterations,
            pseudo_mask_threshold=config.pseudo_mask_threshold,
            correction_high_confidence_threshold=config.correction_threshold,
            knn_k=config.knn_k,
            knn_min_vote_ratio=config.knn_min_vote_ratio,
            use_knn_agreement=config.use_knn_agreement,
            finetune_max_epochs=config.bootstrap_epochs,
            finetune_early_stop_patience=config.bootstrap_patience,
            finetune_early_stop_min_delta=config.bootstrap_min_delta,
            finetune_learning_rate=config.bootstrap_lr,
            finetune_optimizer_name=config.bootstrap_optimizer,
        )

        final_model = bootstrap_result.final_model
        final_target_embeddings, _ = extract_embeddings(
            final_model,
            data_module.inference_dataloader(),
            device,
        )
        final_labels_encoded = bootstrap_result.final_labels
        final_confidences = bootstrap_result.final_confidences
        changed_mask = bootstrap_result.changed_from_initial_mask
        final_diagnostics = {
            "mode": "iterative_bootstrap",
            "changed_labels": int(changed_mask.sum()),
            "changed_ratio": float(changed_mask.mean()),
            "iteration_history": bootstrap_result.iteration_history,
            "stability_summary": bootstrap_result.stability_summary,
        }

    final_labels = _decode_class_labels(final_labels_encoded, class_labels)
    model_checkpoint_path = output_dirs["models"] / "bootstrap_model.pt"
    save_model_checkpoint(final_model, model_checkpoint_path)

    diagnostics_config = config.to_diagnostics_config()
    diagnostics_config["resolved_num_classes"] = num_classes
    diagnostics_config["resolved_sample_shape"] = list(sample_shape)
    diagnostics_config["class_labels"] = class_labels.tolist()
    diagnostics_config["seed_dataset_type"] = type(seed_dataset_raw).__name__
    diagnostics_config["target_dataset_type"] = type(target_dataset_raw).__name__

    np.savez_compressed(
        output_dirs["labels"] / "initial_pseudo_labels.npz",
        labels=initial_labels,
        confidences=pseudo_result.confidences,
        cluster_ids=pseudo_result.cluster_ids,
    )
    np.savez_compressed(
        output_dirs["labels"] / "final_labels.npz",
        labels=final_labels,
        confidences=final_confidences,
        changed_mask=changed_mask,
    )
    _save_prelabeled_target_dataset(
        output_path=output_dirs["labels"] / "prelabeled_target_dataset.npz",
        target_dataset=target_dataset,
        initial_labels=initial_labels,
        final_labels=final_labels,
        final_confidences=final_confidences,
        changed_mask=changed_mask,
        manual_review_threshold=config.manual_review_threshold,
    )

    save_embedding_visualization(
        final_target_embeddings,
        final_labels,
        output_dirs["figures"] / "final_target_labels_umap.png",
        title="Target Embeddings (Final Labels)",
        legend_title="Class",
    )

    target_true_labels = _extract_optional_labels(target_dataset)
    ground_truth_evaluation = _save_ground_truth_evaluation_artifacts(
        output_dirs=output_dirs,
        class_labels=class_labels,
        target_true_labels=target_true_labels,
        initial_labels=initial_labels,
        final_labels=final_labels,
        final_confidences=final_confidences,
        final_target_embeddings=final_target_embeddings,
        manual_review_threshold=config.manual_review_threshold,
    )

    save_json(
        {
            "config": diagnostics_config,
            "device": str(device),
            "model_checkpoint": str(model_checkpoint_path),
            "model_parameter_count": int(
                sum(parameter.numel() for parameter in final_model.parameters())
            ),
            "target_sample_count": int(final_labels.shape[0]),
            "cluster_to_class": {
                str(cluster_id): int(class_labels[class_id])
                for cluster_id, class_id in pseudo_result.cluster_to_class.items()
            },
            "prelabeled_target_dataset": {
                "path": str(output_dirs["labels"] / "prelabeled_target_dataset.npz"),
                "manual_review_threshold": config.manual_review_threshold,
                "manual_review_count": int(
                    np.sum(final_confidences < config.manual_review_threshold)
                ),
                "auto_labeled_count": int(
                    np.sum(final_confidences >= config.manual_review_threshold)
                ),
            },
            "final_labeling": final_diagnostics,
            "ground_truth_evaluation": ground_truth_evaluation,
        },
        output_dirs["metrics"] / "pipeline_diagnostics.json",
    )
    LOGGER.info("Pipeline complete. Outputs written to %s", config.output_dir)

    return PipelineResult(
        model=final_model,
        model_checkpoint_path=model_checkpoint_path,
        initial_labels=initial_labels,
        initial_confidences=pseudo_result.confidences,
        final_labels=final_labels,
        final_confidences=final_confidences,
        changed_mask=changed_mask,
        output_dirs=output_dirs,
        target_ground_truth_available=target_true_labels is not None,
    )


def main() -> None:
    """Run the command-line entry point for the pipeline."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    result = run_pipeline(parse_args())
    LOGGER.info("Model checkpoint: %s", result.model_checkpoint_path)
    LOGGER.info("Final labels archive: %s", result.output_dirs["labels"] / "final_labels.npz")
    LOGGER.info(
        "Diagnostics JSON: %s",
        result.output_dirs["metrics"] / "pipeline_diagnostics.json",
    )


def _resolve_runtime_device(device_name: str | None) -> torch.device:
    """Resolve the requested device or choose a sensible default."""
    if device_name is None:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    device = torch.device(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but it is not available.")
    if device.type == "mps":
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is None or not mps_backend.is_available():
            raise ValueError("MPS was requested, but it is not available.")
    return device


def _infer_sample_shape(dataset: IndexableDataset) -> tuple[int, ...]:
    """Infer the image tensor shape from the first dataset sample."""
    if len(dataset) == 0:
        raise ValueError("seed_dataset must not be empty")

    sample = dataset[0]
    if not isinstance(sample, (tuple, list)) or len(sample) < 1:
        raise TypeError("dataset samples must be tuple-like with an image first")

    image = sample[0]
    if not isinstance(image, torch.Tensor):
        raise TypeError("dataset image must be a torch.Tensor")
    return tuple(int(dim) for dim in image.shape)


def _extract_required_labels(
    dataset: IndexableDataset,
    *,
    dataset_name: str,
) -> np.ndarray:
    """Extract labels from a dataset and require that they are fully present."""
    labels = _extract_optional_labels(dataset)
    if labels is None:
        raise ValueError(f"{dataset_name}_dataset must provide ground-truth labels")
    return labels


def _extract_optional_labels(dataset: IndexableDataset) -> np.ndarray | None:
    """Return dataset labels when available, otherwise ``None``."""
    labels: list[int] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) < 2:
            return None

        label_value = sample[1]
        if isinstance(label_value, torch.Tensor):
            label_array = label_value.detach().cpu().numpy().reshape(-1)
        else:
            label_array = np.asarray(label_value).reshape(-1)
        if label_array.size != 1:
            raise ValueError("dataset labels must be scalar values")
        labels.append(int(label_array.item()))

    if not labels:
        raise ValueError("dataset must not be empty")

    labels_array = np.asarray(labels, dtype=np.int64)
    if np.any(labels_array < 0):
        return None
    return labels_array


def _encode_class_labels(labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Encode arbitrary class labels into a contiguous ``0..C-1`` space."""
    class_labels, encoded_labels = np.unique(labels, return_inverse=True)
    return encoded_labels.astype(np.int64), class_labels.astype(np.int64)


def _decode_class_labels(
    encoded_labels: np.ndarray,
    class_labels: np.ndarray,
) -> np.ndarray:
    """Decode contiguous class ids back to the original dataset labels."""
    return np.asarray(class_labels[encoded_labels], dtype=np.int64)


def _create_pipeline_model(
    *,
    config: PipelineConfig,
    num_classes: int,
    sample_shape: tuple[int, ...],
) -> nn.Module:
    """Create the configured model and validate any custom model contract."""
    if config.model_factory_path is None:
        return create_model(num_classes=num_classes, sample_shape=sample_shape)

    factory = _load_model_factory(config.model_factory_path)
    model = factory(num_classes=num_classes, sample_shape=sample_shape)
    if not isinstance(model, nn.Module):
        raise TypeError("model_factory_path must resolve to a callable returning nn.Module")
    _validate_custom_model_contract(
        model=model,
        num_classes=num_classes,
        sample_shape=sample_shape,
    )
    return model


def _load_model_factory(model_factory_path: str) -> ModelFactory:
    """Load a model factory from ``module.path:callable_name`` syntax."""
    module_path, callable_name = model_factory_path.split(":", maxsplit=1)
    if not module_path or not callable_name:
        raise ValueError(
            "model_factory_path must use the 'module.path:callable_name' format"
        )

    module = importlib.import_module(module_path)
    factory = getattr(module, callable_name, None)
    if factory is None:
        raise AttributeError(
            f"Module '{module_path}' does not define '{callable_name}'"
        )
    if not callable(factory):
        raise TypeError(f"Resolved object '{model_factory_path}' is not callable")
    return cast(ModelFactory, factory)


def _validate_custom_model_contract(
    *,
    model: nn.Module,
    num_classes: int,
    sample_shape: tuple[int, ...],
) -> None:
    """Validate that a custom model returns ``(embeddings, logits)``."""
    was_training = model.training
    model.eval()
    example_batch = torch.zeros((2, *sample_shape), dtype=torch.float32)
    with torch.inference_mode():
        output = model(example_batch)
    if was_training:
        model.train()

    if not isinstance(output, tuple) or len(output) != 2:
        raise TypeError(
            "Custom models must return a tuple of (embeddings, logits) from forward"
        )

    embeddings, logits = output
    if not isinstance(embeddings, torch.Tensor) or not isinstance(logits, torch.Tensor):
        raise TypeError("Custom model forward outputs must both be torch.Tensor")
    if embeddings.shape[0] != example_batch.shape[0]:
        raise ValueError("Custom model embeddings must preserve the batch dimension")
    if logits.shape != (example_batch.shape[0], num_classes):
        raise ValueError(
            "Custom model logits must have shape [batch_size, num_classes]"
        )


def _save_ground_truth_evaluation_artifacts(
    *,
    output_dirs: dict[str, Path],
    class_labels: np.ndarray,
    target_true_labels: np.ndarray | None,
    initial_labels: np.ndarray,
    final_labels: np.ndarray,
    final_confidences: np.ndarray,
    final_target_embeddings: np.ndarray,
    manual_review_threshold: float,
) -> dict[str, object]:
    """Save target-ground-truth evaluation artifacts when labels are available."""
    if target_true_labels is None:
        LOGGER.info(
            "Target dataset labels not available. Skipping ground-truth evaluation outputs."
        )
        return {"available": False}

    figures_dir = output_dirs["figures"]
    metrics_dir = output_dirs["metrics"]
    class_label_list = [int(label) for label in class_labels.tolist()]

    save_embedding_visualization(
        final_target_embeddings,
        target_true_labels,
        figures_dir / "target_ground_truth_labels_umap.png",
        title="Target Embeddings (Ground-Truth Labels)",
        legend_title="Class",
    )
    save_confusion_matrix_figure(
        target_true_labels,
        initial_labels,
        figures_dir / "confusion_initial_labels.png",
        title="Initial Labels vs Ground Truth",
        class_labels=class_label_list,
    )
    save_confusion_matrix_figure(
        target_true_labels,
        final_labels,
        figures_dir / "confusion_final_labels.png",
        title="Final Labels vs Ground Truth",
        class_labels=class_label_list,
    )

    initial_report = classification_report_text(
        target_true_labels,
        initial_labels,
        class_labels=class_label_list,
    )
    final_report = classification_report_text(
        target_true_labels,
        final_labels,
        class_labels=class_label_list,
    )
    (metrics_dir / "classification_report_initial.txt").write_text(
        initial_report,
        encoding="utf-8",
    )
    (metrics_dir / "classification_report_final.txt").write_text(
        final_report,
        encoding="utf-8",
    )

    auto_labeled_mask = final_confidences >= manual_review_threshold
    auto_labeled_report_path = (
        metrics_dir / "classification_report_final_auto_labeled.txt"
    )
    auto_labeled_evaluation = _save_auto_labeled_classification_report(
        output_path=auto_labeled_report_path,
        target_true_labels=target_true_labels,
        final_labels=final_labels,
        auto_labeled_mask=auto_labeled_mask,
        class_label_list=class_label_list,
        manual_review_threshold=manual_review_threshold,
    )

    initial_metrics = compute_metrics(target_true_labels, initial_labels)
    final_metrics = compute_metrics(target_true_labels, final_labels)
    evaluation_summary = {
        "available": True,
        "initial_metrics": initial_metrics,
        "final_metrics": final_metrics,
        "final_auto_labeled_evaluation": auto_labeled_evaluation,
    }
    save_json(
        evaluation_summary,
        metrics_dir / "ground_truth_evaluation.json",
    )
    return evaluation_summary


def _save_auto_labeled_classification_report(
    *,
    output_path: Path,
    target_true_labels: np.ndarray,
    final_labels: np.ndarray,
    auto_labeled_mask: np.ndarray,
    class_label_list: list[int],
    manual_review_threshold: float,
) -> dict[str, object]:
    """Save a classification report for samples above the review threshold."""
    selected_count = int(auto_labeled_mask.sum())
    if selected_count == 0:
        output_path.write_text(
            (
                "No samples met the manual review threshold for the final "
                "auto-labeled subset.\n"
            ),
            encoding="utf-8",
        )
        return {
            "available": False,
            "threshold": manual_review_threshold,
            "sample_count": 0,
            "coverage": 0.0,
            "report_path": str(output_path),
        }

    filtered_true_labels = target_true_labels[auto_labeled_mask]
    filtered_final_labels = final_labels[auto_labeled_mask]
    filtered_report = classification_report_text(
        filtered_true_labels,
        filtered_final_labels,
        class_labels=class_label_list,
    )
    output_path.write_text(filtered_report, encoding="utf-8")
    return {
        "available": True,
        "threshold": manual_review_threshold,
        "sample_count": selected_count,
        "coverage": float(auto_labeled_mask.mean()),
        "metrics": compute_metrics(filtered_true_labels, filtered_final_labels),
        "report_path": str(output_path),
    }


def _save_prelabeled_target_dataset(
    *,
    output_path: Path,
    target_dataset: IndexableDataset,
    initial_labels: np.ndarray,
    final_labels: np.ndarray,
    final_confidences: np.ndarray,
    changed_mask: np.ndarray,
    manual_review_threshold: float,
) -> None:
    """Save the final pseudo-labeled target set with review metadata."""
    images = _dataset_images_to_numpy(target_dataset)
    if images.shape[0] != final_labels.shape[0]:
        raise ValueError("target_dataset length must match final_labels length")

    sample_index = np.arange(final_labels.shape[0], dtype=np.int64)
    needs_manual_review = final_confidences < manual_review_threshold
    np.savez_compressed(
        output_path,
        images=images,
        labels=np.asarray(final_labels, dtype=np.int64),
        sample_index=sample_index,
        initial_label=np.asarray(initial_labels, dtype=np.int64),
        confidence=np.asarray(final_confidences, dtype=np.float32),
        needs_manual_review=np.asarray(needs_manual_review, dtype=bool),
        changed_mask=np.asarray(changed_mask, dtype=bool),
    )


def _dataset_images_to_numpy(dataset: IndexableDataset) -> np.ndarray:
    """Convert a dataset of image samples into a single NumPy array."""
    images: list[np.ndarray] = []
    for index in range(len(dataset)):
        sample = dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) < 1:
            raise TypeError("Each dataset sample must be tuple-like with an image first")

        image = sample[0]
        image_array = np.asarray(image, dtype=np.float32)
        images.append(image_array)

    if not images:
        raise ValueError("target_dataset must not be empty")
    return np.stack(images, axis=0)


class EncodedLabelDataset(Dataset[tuple[torch.Tensor, torch.Tensor]]):
    """Wrap a labeled dataset and replace labels with contiguous class ids."""

    def __init__(
        self,
        *,
        base_dataset: Dataset[Any],
        encoded_labels: np.ndarray,
    ) -> None:
        """Store the wrapped dataset and encoded labels."""
        self.base_dataset = base_dataset
        self.encoded_labels = torch.as_tensor(encoded_labels, dtype=torch.long)
        sized_base_dataset = cast(IndexableDataset, base_dataset)
        if len(sized_base_dataset) != int(self.encoded_labels.shape[0]):
            raise ValueError("encoded_labels length must match base_dataset length")

    def __len__(self) -> int:
        """Return the dataset length."""
        sized_base_dataset = cast(IndexableDataset, self.base_dataset)
        return len(sized_base_dataset)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the image with its encoded class label."""
        sample = self.base_dataset[index]
        if not isinstance(sample, (tuple, list)) or len(sample) < 1:
            raise TypeError("base dataset samples must be tuple-like with an image first")

        image = sample[0]
        if not isinstance(image, torch.Tensor):
            raise TypeError(
                f"Expected dataset image to be torch.Tensor, got {type(image).__name__}"
            )
        return image, self.encoded_labels[index]


if __name__ == "__main__":
    main()
