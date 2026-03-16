"""Shared helpers for dataset-specific example runners."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any

import numpy as np
from torch.utils.data import Dataset, Subset

if TYPE_CHECKING:
    from argparse import ArgumentParser, Namespace


LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure a concise logging format for example scripts."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def find_project_root(start: Path) -> Path:
    """Locate the repository root from an example script location."""
    for candidate in (start, *start.parents):
        if (candidate / "src").is_dir() and (candidate / "pyproject.toml").is_file():
            return candidate
    raise RuntimeError("Could not find the project root from the current path.")


def ensure_project_root_on_path(project_root: Path) -> None:
    """Add the repository root to ``sys.path`` if it is not already present."""
    project_root_str = str(project_root)
    if project_root_str not in sys.path:
        sys.path.insert(0, project_root_str)


def add_common_bootstrap_args(
    parser: "ArgumentParser",
    *,
    default_output_dir: Path,
    download_help_text: str,
) -> "ArgumentParser":
    """Populate a parser with the shared example bootstrap arguments."""
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=default_output_dir)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--max-epochs", type=int, default=40)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--cross-entropy-smoothing", type=float, default=0.1)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--iterative-bootstrap",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--bootstrap-iterations", type=int, default=10)
    parser.add_argument("--pseudo-mask-threshold", type=float, default=0.8)
    parser.add_argument("--correction-threshold", type=float, default=0.5)
    parser.add_argument("--knn-k", type=int, default=10)
    parser.add_argument("--knn-min-vote-ratio", type=float, default=0.7)
    parser.add_argument(
        "--use-knn-agreement",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--manual-review-threshold", type=float, default=0.7)
    parser.add_argument("--bootstrap-epochs", type=int, default=4)
    parser.add_argument("--bootstrap-patience", type=int, default=1)
    parser.add_argument("--bootstrap-lr", type=float, default=5e-4)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=download_help_text,
    )
    return parser


def build_balanced_seed_subset(
    seed_dataset: Dataset[Any],
    *,
    sample_count: int,
    seed: int,
) -> Dataset[Any]:
    """Build a class-balanced subset of a labeled seed dataset."""
    if sample_count < 1:
        raise ValueError("sample_count must be >= 1")

    dataset_size = len(seed_dataset)
    if sample_count > dataset_size:
        raise ValueError("sample_count must not exceed the seed dataset size")

    labels = np.asarray(
        [int(seed_dataset[index][1]) for index in range(dataset_size)],
        dtype=np.int64,
    )
    unique_labels = np.unique(labels)
    class_count = int(unique_labels.size)
    if sample_count < class_count:
        raise ValueError(
            "sample_count must be at least the number of seed classes to keep "
            "every class represented"
        )

    rng = np.random.default_rng(seed)
    shuffled_labels = unique_labels.copy()
    rng.shuffle(shuffled_labels)
    base_per_class = sample_count // class_count
    remainder = sample_count % class_count
    selected_indices: list[int] = []

    for class_offset, class_label in enumerate(shuffled_labels):
        class_indices = np.flatnonzero(labels == class_label)
        rng.shuffle(class_indices)
        take_count = base_per_class + (1 if class_offset < remainder else 0)
        if class_indices.shape[0] < take_count:
            raise ValueError(
                f"Not enough samples for class {int(class_label)} to build a "
                "balanced subset"
            )
        selected_indices.extend(class_indices[:take_count].tolist())

    rng.shuffle(selected_indices)
    return Subset(seed_dataset, selected_indices)


def build_pipeline_config(
    args: "Namespace",
    *,
    data_dir: Path,
    output_dir: Path,
    seed_dataset: Dataset[Any],
    target_dataset: Dataset[Any],
    model_factory_path: str | None = None,
):
    """Build the shared pipeline config for example runners."""
    from src.run_pipeline import PipelineConfig

    return PipelineConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        seed_dataset=seed_dataset,
        target_dataset=target_dataset,
        model_factory_path=model_factory_path,
        batch_size=args.batch_size,
        max_epochs=args.max_epochs,
        early_stop_patience=args.early_stop_patience,
        cross_entropy_smoothing=args.cross_entropy_smoothing,
        learning_rate=args.learning_rate,
        device=args.device,
        seed=args.seed,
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
        bootstrap_lr=args.bootstrap_lr,
    )
