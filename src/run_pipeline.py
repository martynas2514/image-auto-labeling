"""Run the bootstrap pipeline and save labels, confidences, and diagnostics."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, fields
import logging
from pathlib import Path
from typing import Any, Protocol, cast

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset

from src.bootstrap import run_iterative_bootstrap
from src.data import PseudoLabelDataModule, TensorFileDataset, IndexableDataset
from src.evaluation import save_embedding_visualization
from src.pseudo_label import generate_pseudo_labels
from src.model import create_model
from src.train_embedder import extract_embeddings, save_model_checkpoint, train_model
from src.utils import ensure_output_dirs, save_json, set_seed

LOGGER = logging.getLogger(__name__)



@dataclass(frozen=True)
class PipelineConfig:
    """Store runtime configuration for the bootstrap pipeline.

    The pipeline accepts exactly one dataset source:

    - in-memory datasets via ``seed_dataset`` and ``target_dataset``
    - file-backed datasets via ``seed_dataset_path`` and ``target_dataset_path``

    Seed datasets must yield labeled ``(image, label)`` samples. Target
    datasets must yield the same shape, although target labels are not used by
    the pipeline stages themselves.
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
    iterative_bootstrap: bool = False
    bootstrap_iterations: int = 10
    pseudo_mask_threshold: float = 0.9
    correction_threshold: float = 0.9
    manual_review_threshold: float = 0.98
    bootstrap_epochs: int = 4
    bootstrap_patience: int = 1
    bootstrap_min_delta: float = 1e-3
    bootstrap_lr: float = 5e-4
    bootstrap_optimizer: str = "SGD"

    def __post_init__(self) -> None:
        """Validate scalar settings and dataset-source configuration.

        Raises:
            ValueError: If a numeric setting is out of range or the dataset
                source configuration is incomplete or ambiguous.
        """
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
        if self.bootstrap_iterations < 1:
            raise ValueError("bootstrap_iterations must be >= 1")
        if not 0 <= self.pseudo_mask_threshold <= 1:
            raise ValueError("pseudo_mask_threshold must be between 0 and 1")
        if not 0 <= self.correction_threshold <= 1:
            raise ValueError("correction_threshold must be between 0 and 1")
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
        """Load and return the configured seed and target datasets.

        Returns:
            The seed dataset and target dataset used by the pipeline.
        """
        if self.seed_dataset is not None and self.target_dataset is not None:
            return self.seed_dataset, self.target_dataset
        assert self.seed_dataset_path is not None
        assert self.target_dataset_path is not None
        return (
            TensorFileDataset(self.seed_dataset_path),
            TensorFileDataset(self.target_dataset_path),
        )

    def to_diagnostics_config(self) -> dict[str, object]:
        """Return a JSON-safe config payload for saved diagnostics.

        Runtime-only dataset objects are excluded because they are not
        serializable. Paths are converted to strings so the payload can be
        written directly to JSON.
        """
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
    """Store the main outputs produced by the bootstrap pipeline.

    Attributes:
        model: Final model instance after optional bootstrap fine-tuning.
        model_checkpoint_path: Path to the saved model checkpoint.
        initial_labels: Pseudo-labels produced by the initial clustering step.
        initial_confidences: Confidence scores aligned with
            ``initial_labels``.
        final_labels: Final labels returned by the pipeline.
        final_confidences: Confidence scores aligned with ``final_labels``.
        changed_mask: Boolean mask showing which labels changed relative to
            the initial clustering output.
        output_dirs: Output directory mapping returned by
            ``ensure_output_dirs``.
    """

    model: nn.Module
    model_checkpoint_path: Path
    initial_labels: np.ndarray
    initial_confidences: np.ndarray
    final_labels: np.ndarray
    final_confidences: np.ndarray
    changed_mask: np.ndarray
    output_dirs: dict[str, Path]


def parse_args() -> PipelineConfig:
    """Parse CLI arguments and build a validated pipeline config.

    Returns:
        A validated ``PipelineConfig`` instance built from command-line
        arguments.
    """
    parser = argparse.ArgumentParser(description="Bootstrapping pipeline")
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
    parser.add_argument("--iterative-bootstrap", action="store_true")
    parser.add_argument("--bootstrap-iterations", type=int, default=10)
    parser.add_argument("--pseudo-mask-threshold", type=float, default=0.9)
    parser.add_argument("--correction-threshold", type=float, default=0.9)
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
        iterative_bootstrap=args.iterative_bootstrap,
        bootstrap_iterations=args.bootstrap_iterations,
        pseudo_mask_threshold=args.pseudo_mask_threshold,
        correction_threshold=args.correction_threshold,
        manual_review_threshold=args.manual_review_threshold,
        bootstrap_epochs=args.bootstrap_epochs,
        bootstrap_patience=args.bootstrap_patience,
        bootstrap_min_delta=args.bootstrap_min_delta,
        bootstrap_lr=args.bootstrap_lr,
        bootstrap_optimizer=args.bootstrap_optimizer,
    )


def run_pipeline(config: PipelineConfig) -> PipelineResult:
    """Run the end-to-end bootstrap pipeline.

    The pipeline performs these stages in order:

    1. Set random seeds and output locations.
    2. Load the configured seed and target datasets.
    3. Train the initial model on the seed dataset only.
    4. Extract embeddings for seed and target samples.
    5. Cluster target embeddings and assign initial pseudo-labels.
    6. Optionally run iterative bootstrap refinement.
    7. Save labels, checkpoint, visualization, and diagnostics.

    Args:
        config: Validated runtime configuration for the pipeline.

    Returns:
        A ``PipelineResult`` containing the final model and saved outputs.
    """
    # Initialize reproducibility and output locations before any data or model
    # objects are created.
    set_seed(config.seed)
    output_dirs = ensure_output_dirs(config.output_dir)
    device = _resolve_runtime_device(config.device)
    LOGGER.info("Using device: %s", device)

    # Load the labeled seed split and the unlabeled target split, then build
    # the shared dataloaders used across training, inference, and bootstrap.
    seed_dataset_raw, target_dataset_raw = config.load_datasets()
    seed_dataset = cast(IndexableDataset, seed_dataset_raw)
    target_dataset = cast(IndexableDataset, target_dataset_raw)

    data_module = PseudoLabelDataModule(
        seed_dataset=seed_dataset_raw,
        inference_dataset=target_dataset_raw,
        val_ratio=config.val_ratio,
        batch_size=config.batch_size,
        seed=config.seed,
        num_workers=config.num_workers,
    )

    seed_labels = np.asarray(
        [int(seed_dataset[index][1]) for index in range(len(seed_dataset))],
        dtype=np.int64,
    )

    num_classes = (
        config.num_classes
        if config.num_classes is not None
        else int(np.unique(seed_labels).size)
    )

    # Stage 1: train the initial classifier/embedder only on the seed set.
    model = create_model(num_classes=num_classes)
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

    # Stage 2: extract embeddings for both seed and target samples so the
    # target set can be clustered in embedding space.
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

    # Stage 3: cluster target embeddings and map each cluster to a semantic
    # digit class using the labeled seed embeddings.
    pseudo_result = generate_pseudo_labels(
        seed_embeddings=seed_embeddings,
        target_embeddings=target_embeddings,
        seed_labels=seed_labels,
        num_clusters=num_classes,
        random_state=config.seed,
    )

    save_embedding_visualization(
        target_embeddings,
        pseudo_result.hard_labels,
        output_dirs["figures"] / "initial_target_labels_umap.png",
        title="Target Embeddings (KMeans Labels)",
        legend_title="Label",
    )

    final_model = model
    final_target_embeddings = target_embeddings
    final_labels = pseudo_result.hard_labels
    final_confidences = pseudo_result.confidences
    changed_mask = np.zeros_like(final_labels, dtype=bool)
    final_diagnostics: dict[str, object] = {
        "mode": "initial_clustering",
        "changed_labels": 0,
        "changed_ratio": 0.0,
    }

    # Stage 4: optionally refine the initial pseudo-labels by fine-tuning on
    # confident samples and correcting likely mistakes.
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
        final_labels = bootstrap_result.final_labels
        final_confidences = bootstrap_result.final_confidences
        changed_mask = bootstrap_result.changed_from_initial_mask
        final_diagnostics = {
            "mode": "iterative_bootstrap",
            "changed_labels": int(changed_mask.sum()),
            "changed_ratio": float(changed_mask.mean()),
            "iteration_history": bootstrap_result.iteration_history,
            "stability_summary": bootstrap_result.stability_summary,
        }

    # Stage 5: persist the model, label artifacts, and diagnostics so the
    # generated pseudo-labeled target set can be reused outside this run.
    model_checkpoint_path = output_dirs["models"] / "bootstrap_model.pt"
    save_model_checkpoint(final_model, model_checkpoint_path)
    diagnostics_config = config.to_diagnostics_config()
    diagnostics_config["resolved_num_classes"] = num_classes
    diagnostics_config["seed_dataset_type"] = type(seed_dataset_raw).__name__
    diagnostics_config["target_dataset_type"] = type(target_dataset_raw).__name__

    np.savez_compressed(
        output_dirs["labels"] / "initial_pseudo_labels.npz",
        labels=pseudo_result.hard_labels,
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
        initial_labels=pseudo_result.hard_labels,
        final_labels=final_labels,
        final_confidences=final_confidences,
        changed_mask=changed_mask,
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
                str(cluster_id): int(class_id)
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
        },
        output_dirs["metrics"] / "pipeline_diagnostics.json",
    )
    save_embedding_visualization(
        final_target_embeddings,
        final_labels,
        output_dirs["figures"] / "final_target_labels_umap.png",
        title="Target Embeddings (Final Labels)",
        legend_title="Label",
    )
    LOGGER.info("Pipeline complete. Outputs written to %s", config.output_dir)

    return PipelineResult(
        model=final_model,
        model_checkpoint_path=model_checkpoint_path,
        initial_labels=pseudo_result.hard_labels,
        initial_confidences=pseudo_result.confidences,
        final_labels=final_labels,
        final_confidences=final_confidences,
        changed_mask=changed_mask,
        output_dirs=output_dirs,
    )


def main() -> None:
    """Run the command-line entry point for the pipeline."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run_pipeline(parse_args())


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
    """Save the final pseudo-labeled target set with review metadata.

    Args:
        output_path: Location of the compressed NumPy archive to write.
        target_dataset: Target samples whose images should be saved.
        initial_labels: Initial pseudo-labels before correction.
        final_labels: Final pseudo-labels after optional correction.
        final_confidences: Confidence scores aligned with ``final_labels``.
        changed_mask: Boolean mask indicating which labels changed.
        manual_review_threshold: Confidence cutoff below which a sample should
            be sent for manual review.
    """
    # Materialize the target images so the saved `.npz` can be reloaded as a
    # standalone PyTorch-style dataset file with `images` and `labels`.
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
    """Convert a dataset of image samples into a single NumPy array.

    Args:
        dataset: Dataset whose samples store the image as the first element.

    Returns:
        A float32 NumPy array with shape ``(num_samples, ...)`` containing the
        stacked image tensors.
    """
    # Read samples one by one so this works with any Dataset implementation
    # that returns `(image, label)`-style tuples.
    images: list[np.ndarray] = []

    for index in range(len(dataset)):
        sample = dataset[index]
        if not isinstance(sample, tuple) or len(sample) < 1:
            raise TypeError("Each dataset sample must be a tuple with an image first")

        image = sample[0]
        image_array = np.asarray(image, dtype=np.float32)
        images.append(image_array)

    if not images:
        raise ValueError("target_dataset must not be empty")

    return np.stack(images, axis=0)


if __name__ == "__main__":
    main()
