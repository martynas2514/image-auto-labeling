"""
Run the MNIST bootstrapping solution end to end.

This script is the top-level entrypoint for the assignment. It downloads
MNIST through ``torchvision``, uses the test split as the labeled seed set,
auto-labels the training split, applies the unsupervised correction stage,
and saves both the pipeline outputs and evaluation artifacts.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any

from torch.utils.data import Dataset

if TYPE_CHECKING:
    from src.run_pipeline import PipelineResult


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments for the MNIST solution script.

    Returns:
        Parsed command-line arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Download MNIST, run the bootstrapping pipeline, and save "
            "evaluation outputs."
        )
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/mnist_example"),
    )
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
    parser.add_argument("--manual-review-threshold", type=float, default=0.7)
    parser.add_argument("--bootstrap-epochs", type=int, default=4)
    parser.add_argument("--bootstrap-patience", type=int, default=1)
    parser.add_argument("--bootstrap-lr", type=float, default=5e-4)
    parser.add_argument(
        "--download",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Download MNIST if it is not already present in data-dir.",
    )
    return parser.parse_args()


def configure_logging() -> None:
    """
    Configure logging for the solution script.
    """
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )


def load_mnist_datasets(
    data_dir: Path,
    *,
    download: bool,
) -> tuple[Dataset[Any], Dataset[Any]]:
    """
    Load the MNIST seed and target datasets via ``torchvision``.

    Args:
        data_dir:
            Root directory where MNIST files are stored or downloaded.
        download:
            Whether to download missing files.

    Returns:
        The MNIST test split as the seed dataset and the training split as
        the target dataset.
    """
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for this script. Run "
            "`uv sync` and then "
            "`uv run python run_mnist_bootstrapping.py`."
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


def save_evaluation_artifacts(
    *,
    batch_size: int,
    num_workers: int,
    output_dir: Path,
    result: PipelineResult,
    target_dataset: Dataset[Any],
) -> None:
    """
    Compute and save ground-truth evaluation outputs for the target split.

    Args:
        batch_size:
            Batch size for the evaluation dataloader.
        num_workers:
            Number of dataloader workers.
        output_dir:
            Base output directory for figures and metrics.
        result:
            Pipeline result object returned by ``run_pipeline``.
        target_dataset:
            Target MNIST dataset with ground-truth labels.
    """
    from torch.utils.data import DataLoader

    from src.evaluation import (
        classification_report_text,
        compute_metrics,
        save_confusion_matrix_figure,
        save_embedding_visualization,
    )
    from src.train_embedder import extract_embeddings

    try:
        device = next(result.model.parameters()).device
    except StopIteration as exc:
        raise ValueError(
            "The trained model has no parameters to infer a device from."
        ) from exc

    target_loader = DataLoader(
        target_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    target_embeddings, _, target_true_labels = extract_embeddings(
        result.model,
        target_loader,
        device,
        return_targets=True,
    )

    figures_dir = output_dir / "figures"
    metrics_dir = output_dir / "metrics"
    figures_dir.mkdir(parents=True, exist_ok=True)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    save_embedding_visualization(
        target_embeddings,
        target_true_labels,
        figures_dir / "target_ground_truth_labels_umap.png",
        title="Target Embeddings (Ground-Truth Labels)",
        legend_title="Label",
    )
    save_confusion_matrix_figure(
        target_true_labels,
        result.initial_labels,
        figures_dir / "confusion_initial_labels.png",
        title="Initial Labels vs Ground Truth",
    )
    save_confusion_matrix_figure(
        target_true_labels,
        result.final_labels,
        figures_dir / "confusion_final_labels.png",
        title="Final Labels vs Ground Truth",
    )

    initial_report = classification_report_text(
        target_true_labels,
        result.initial_labels,
    )
    final_report = classification_report_text(
        target_true_labels,
        result.final_labels,
    )
    (metrics_dir / "classification_report_initial.txt").write_text(
        initial_report,
        encoding="utf-8",
    )
    (metrics_dir / "classification_report_final.txt").write_text(
        final_report,
        encoding="utf-8",
    )

    initial_metrics = compute_metrics(target_true_labels, result.initial_labels)
    final_metrics = compute_metrics(target_true_labels, result.final_labels)

    LOGGER.info("Initial metrics: %s", initial_metrics)
    LOGGER.info("Final metrics: %s", final_metrics)
    LOGGER.info("Saved evaluation artifacts to %s", output_dir)


def main() -> None:
    """
    Download MNIST, run the pipeline, and save output artifacts.
    """
    from src.run_pipeline import PipelineConfig, run_pipeline

    configure_logging()
    args = parse_args()

    data_dir = PROJECT_ROOT / args.data_dir
    output_dir = PROJECT_ROOT / args.output_dir

    LOGGER.info("Loading MNIST into %s", data_dir)
    seed_dataset, target_dataset = load_mnist_datasets(
        data_dir,
        download=args.download,
    )

    config = PipelineConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        seed_dataset=seed_dataset,
        target_dataset=target_dataset,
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
        manual_review_threshold=args.manual_review_threshold,
        bootstrap_epochs=args.bootstrap_epochs,
        bootstrap_patience=args.bootstrap_patience,
        bootstrap_lr=args.bootstrap_lr,
    )

    LOGGER.info("Running pipeline with outputs under %s", output_dir)
    result = run_pipeline(config)
    save_evaluation_artifacts(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        output_dir=result.output_dirs["base"],
        result=result,
        target_dataset=target_dataset,
    )

    LOGGER.info("Model checkpoint: %s", result.model_checkpoint_path)
    LOGGER.info(
        "Final labels archive: %s",
        result.output_dirs["labels"] / "final_labels.npz",
    )
    LOGGER.info(
        "Diagnostics JSON: %s",
        result.output_dirs["metrics"] / "pipeline_diagnostics.json",
    )


if __name__ == "__main__":
    main()
