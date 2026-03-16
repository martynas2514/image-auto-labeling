"""Run the generic bootstrap pipeline on MNIST with a small seed subset."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

try:
    from examples.common import (
        add_common_bootstrap_args,
        build_balanced_seed_subset,
        build_pipeline_config,
        configure_logging,
        ensure_project_root_on_path,
        find_project_root,
    )
    from examples.mnist_common import (
        load_mnist_datasets,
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
    from mnist_common import (  # type: ignore[no-redef]
        load_mnist_datasets,
    )


LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the small-seed MNIST example."""
    parser = argparse.ArgumentParser(
        description=(
            "Download MNIST, shrink the seed split to a class-balanced subset, "
            "and run the generic bootstrapping pipeline."
        )
    )
    add_common_bootstrap_args(
        parser,
        default_output_dir=Path("outputs/examples/mnist_small_seed_example"),
        download_help_text="Download MNIST if it is not already present in data-dir.",
    )
    parser.add_argument(
        "--seed-sample-count",
        type=int,
        default=50,
        help=(
            "Total number of seed samples to keep. The subset remains "
            "class-balanced across the MNIST digits."
        ),
    )
    return parser.parse_args()


def main() -> None:
    """Run the generic pipeline on MNIST with a small seed subset."""
    configure_logging()
    args = parse_args()

    project_root = find_project_root(Path(__file__).resolve())
    ensure_project_root_on_path(project_root)

    from src.run_pipeline import run_pipeline

    data_dir = project_root / args.data_dir
    output_dir = project_root / args.output_dir

    LOGGER.info("Loading MNIST into %s", data_dir)
    seed_dataset, target_dataset = load_mnist_datasets(
        data_dir,
        download=args.download,
    )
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
    )

    LOGGER.info("Running pipeline with outputs under %s", output_dir)
    result = run_pipeline(config)
    LOGGER.info("Model checkpoint: %s", result.model_checkpoint_path)
    LOGGER.info("Final labels archive: %s", result.output_dirs["labels"] / "final_labels.npz")
    LOGGER.info(
        "Diagnostics JSON: %s",
        result.output_dirs["metrics"] / "pipeline_diagnostics.json",
    )


if __name__ == "__main__":
    main()
