"""Run the generic bootstrap pipeline on the full CIFAR-10 example split."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Any

from torch.utils.data import Dataset

try:
    from examples.common import (
        add_common_bootstrap_args,
        build_balanced_seed_subset,
        build_pipeline_config,
        configure_logging,
        ensure_project_root_on_path,
        find_project_root,
    )
except ModuleNotFoundError:
    from common import (  # type: ignore[no-redef]
        add_common_bootstrap_args,
        build_balanced_seed_subset,
        build_pipeline_config,
        configure_logging,
        ensure_project_root_on_path,
        find_project_root,
    )


LOGGER = logging.getLogger(__name__)
DEFAULT_MODEL_FACTORY_PATH = "examples.cifar_models:create_wide_resnet_28_2"


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the CIFAR-10 example."""
    parser = argparse.ArgumentParser(
        description=(
            "Download CIFAR-10, use the test split as seed data and the training "
            "split as target data, then run the generic bootstrapping pipeline."
        )
    )
    add_common_bootstrap_args(
        parser,
        default_output_dir=Path("outputs/examples/cifar10_example"),
        download_help_text="Download CIFAR-10 if it is not already present in data-dir.",
    )
    parser.add_argument(
        "--seed-sample-count",
        type=int,
        default=None,
        help=(
            "Optional class-balanced seed subset size. When set, the CIFAR-10 "
            "test split is downsampled before training."
        ),
    )
    parser.add_argument(
        "--model-factory-path",
        type=str,
        default=DEFAULT_MODEL_FACTORY_PATH,
        help=(
            "Import path of the model factory to use for this example. The "
            "default is Wide ResNet-28-2 defined in examples/cifar_models.py."
        ),
    )
    return parser.parse_args()


def load_cifar10_datasets(
    data_dir: Path,
    *,
    download: bool,
) -> tuple[Dataset[Any], Dataset[Any]]:
    """Load the CIFAR-10 seed and target datasets via ``torchvision``."""
    try:
        from torchvision import datasets, transforms
    except ModuleNotFoundError as exc:
        raise ModuleNotFoundError(
            "torchvision is required for this example. Run `uv sync` and then "
            "`uv run python -m examples.cifar10_example`."
        ) from exc

    image_transform = transforms.ToTensor()
    seed_dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=False,
        download=download,
        transform=image_transform,
    )
    target_dataset = datasets.CIFAR10(
        root=str(data_dir),
        train=True,
        download=download,
        transform=image_transform,
    )
    return seed_dataset, target_dataset


def main() -> None:
    """Run the generic pipeline on the full CIFAR-10 example split."""
    configure_logging()
    args = parse_args()

    project_root = find_project_root(Path(__file__).resolve())
    ensure_project_root_on_path(project_root)

    from src.run_pipeline import run_pipeline

    data_dir = project_root / args.data_dir
    output_dir = project_root / args.output_dir

    LOGGER.info("Loading CIFAR-10 into %s", data_dir)
    seed_dataset, target_dataset = load_cifar10_datasets(
        data_dir,
        download=args.download,
    )
    if args.seed_sample_count is not None:
        seed_dataset = build_balanced_seed_subset(
            seed_dataset,
            sample_count=args.seed_sample_count,
            seed=args.seed,
        )
        LOGGER.info(
            "Using a class-balanced seed subset with %d samples",
            len(seed_dataset),
        )

    config = build_pipeline_config(
        args,
        data_dir=data_dir,
        output_dir=output_dir,
        seed_dataset=seed_dataset,
        target_dataset=target_dataset,
        model_factory_path=args.model_factory_path,
    )

    LOGGER.info("Using model factory: %s", args.model_factory_path)
    LOGGER.info(
        "Running pipeline with outputs under %s",
        output_dir,
    )
    result = run_pipeline(config)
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
