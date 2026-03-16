from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import TensorDataset

from src.evaluation import classification_report_text, plot_confusion_matrix
from src.run_pipeline import PipelineConfig, run_pipeline


def test_evaluation_helpers_support_nondefault_class_labels() -> None:
    true_labels = np.array([10, 20, 30, 10, 20, 30], dtype=np.int64)
    pred_labels = np.array([10, 30, 30, 20, 20, 10], dtype=np.int64)

    figure, axes = plot_confusion_matrix(true_labels, pred_labels)
    xtick_labels = [tick.get_text() for tick in axes.get_xticklabels()]
    ytick_labels = [tick.get_text() for tick in axes.get_yticklabels()]
    report = classification_report_text(true_labels, pred_labels)

    assert xtick_labels == ["10", "20", "30"]
    assert ytick_labels == ["10", "20", "30"]
    assert "10" in report
    assert "20" in report
    assert "30" in report
    figure.clf()


def test_run_pipeline_supports_file_backed_non_mnist_data(tmp_path: Path) -> None:
    seed_images, seed_labels, target_images, target_labels = _make_synthetic_dataset(
        class_labels=np.array([10, 20, 30], dtype=np.int64),
        sample_shape=(3, 12, 10),
        seed_samples_per_class=4,
        target_samples_per_class=5,
    )
    seed_path = tmp_path / "seed_dataset.npz"
    target_path = tmp_path / "target_dataset.npz"
    _write_dataset(seed_path, images=seed_images, labels=seed_labels)
    _write_dataset(target_path, images=target_images, labels=target_labels)

    output_dir = tmp_path / "outputs_with_labels"
    result = run_pipeline(
        PipelineConfig(
            seed_dataset_path=seed_path,
            target_dataset_path=target_path,
            output_dir=output_dir,
            batch_size=4,
            max_epochs=1,
            early_stop_patience=1,
            manual_review_threshold=0.0,
            iterative_bootstrap=False,
        )
    )

    assert result.target_ground_truth_available is True
    assert result.final_labels.shape == target_labels.shape
    assert set(np.unique(result.final_labels)) <= {10, 20, 30}
    assert (output_dir / "figures" / "confusion_final_labels.png").exists()
    assert (output_dir / "metrics" / "classification_report_final.txt").exists()
    assert (
        output_dir / "metrics" / "classification_report_final_auto_labeled.txt"
    ).exists()
    assert (output_dir / "metrics" / "ground_truth_evaluation.json").exists()

    diagnostics = json.loads(
        (output_dir / "metrics" / "pipeline_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["config"]["resolved_sample_shape"] == [3, 12, 10]
    assert diagnostics["config"]["class_labels"] == [10, 20, 30]
    assert diagnostics["ground_truth_evaluation"]["available"] is True
    assert (
        diagnostics["ground_truth_evaluation"]["final_auto_labeled_evaluation"][
            "available"
        ]
        is True
    )


def test_run_pipeline_skips_ground_truth_artifacts_without_target_labels(
    tmp_path: Path,
) -> None:
    seed_images, seed_labels, target_images, _ = _make_synthetic_dataset(
        class_labels=np.array([4, 7, 9], dtype=np.int64),
        sample_shape=(3, 12, 10),
        seed_samples_per_class=4,
        target_samples_per_class=5,
    )
    seed_path = tmp_path / "seed_dataset.npz"
    target_path = tmp_path / "target_dataset_unlabeled.npz"
    _write_dataset(seed_path, images=seed_images, labels=seed_labels)
    _write_dataset(target_path, images=target_images, labels=None)

    output_dir = tmp_path / "outputs_without_labels"
    result = run_pipeline(
        PipelineConfig(
            seed_dataset_path=seed_path,
            target_dataset_path=target_path,
            output_dir=output_dir,
            batch_size=4,
            max_epochs=1,
            early_stop_patience=1,
            iterative_bootstrap=False,
        )
    )

    assert result.target_ground_truth_available is False
    assert (output_dir / "labels" / "final_labels.npz").exists()
    assert (output_dir / "metrics" / "pipeline_diagnostics.json").exists()
    assert not (output_dir / "figures" / "confusion_final_labels.png").exists()
    assert not (output_dir / "metrics" / "classification_report_final.txt").exists()
    assert not (output_dir / "metrics" / "ground_truth_evaluation.json").exists()

    diagnostics = json.loads(
        (output_dir / "metrics" / "pipeline_diagnostics.json").read_text(
            encoding="utf-8"
        )
    )
    assert diagnostics["ground_truth_evaluation"]["available"] is False


def test_run_pipeline_supports_custom_model_factory(
    tmp_path: Path,
    monkeypatch,
) -> None:
    module_path = tmp_path / "custom_model_factory.py"
    module_path.write_text(
        """
from __future__ import annotations

import torch
from torch import nn

CALL_ARGS: list[tuple[int, tuple[int, ...]]] = []


class RecordedModel(nn.Module):
    def __init__(self, sample_shape: tuple[int, ...], num_classes: int) -> None:
        super().__init__()
        input_channels = sample_shape[0]
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.embedding = nn.Linear(input_channels, 8)
        self.classifier = nn.Linear(8, num_classes)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pooled = self.pool(inputs).flatten(1)
        embeddings = torch.relu(self.embedding(pooled))
        logits = self.classifier(embeddings)
        return embeddings, logits


def create_model(*, num_classes: int, sample_shape: tuple[int, ...]) -> nn.Module:
    CALL_ARGS.append((num_classes, sample_shape))
    return RecordedModel(sample_shape=sample_shape, num_classes=num_classes)
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.syspath_prepend(str(tmp_path))
    importlib.invalidate_caches()

    seed_images, seed_labels, target_images, _ = _make_synthetic_dataset(
        class_labels=np.array([100, 200, 300], dtype=np.int64),
        sample_shape=(3, 12, 10),
        seed_samples_per_class=4,
        target_samples_per_class=4,
    )
    target_placeholder_labels = torch.full((target_images.shape[0],), -1, dtype=torch.long)
    result = run_pipeline(
        PipelineConfig(
            seed_dataset=TensorDataset(
                torch.from_numpy(seed_images),
                torch.from_numpy(seed_labels),
            ),
            target_dataset=TensorDataset(
                torch.from_numpy(target_images),
                target_placeholder_labels,
            ),
            output_dir=tmp_path / "custom_model_outputs",
            batch_size=4,
            max_epochs=1,
            early_stop_patience=1,
            iterative_bootstrap=False,
            model_factory_path="custom_model_factory:create_model",
        )
    )

    custom_module = importlib.import_module("custom_model_factory")
    assert custom_module.CALL_ARGS == [(3, (3, 12, 10))]
    assert result.final_labels.shape[0] == target_images.shape[0]
    assert set(np.unique(result.final_labels)) <= {100, 200, 300}


def _make_synthetic_dataset(
    *,
    class_labels: np.ndarray,
    sample_shape: tuple[int, int, int],
    seed_samples_per_class: int,
    target_samples_per_class: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build a small synthetic image dataset with class-specific patterns."""
    rng = np.random.default_rng(42)
    seed_images: list[np.ndarray] = []
    seed_labels: list[int] = []
    target_images: list[np.ndarray] = []
    target_labels: list[int] = []

    channels, height, width = sample_shape
    row_gradient = np.linspace(0.0, 1.0, num=height, dtype=np.float32).reshape(1, height, 1)
    col_gradient = np.linspace(0.0, 1.0, num=width, dtype=np.float32).reshape(1, 1, width)
    channel_offsets = np.linspace(0.0, 0.2, num=channels, dtype=np.float32).reshape(
        channels,
        1,
        1,
    )

    for class_index, class_label in enumerate(class_labels):
        class_pattern = (
            float(class_index) * 1.5
            + channel_offsets
            + row_gradient
            + col_gradient
        )
        for _ in range(seed_samples_per_class):
            seed_images.append(
                class_pattern + rng.normal(scale=0.05, size=sample_shape).astype(np.float32)
            )
            seed_labels.append(int(class_label))
        for _ in range(target_samples_per_class):
            target_images.append(
                class_pattern + rng.normal(scale=0.08, size=sample_shape).astype(np.float32)
            )
            target_labels.append(int(class_label))

    return (
        np.stack(seed_images, axis=0).astype(np.float32),
        np.asarray(seed_labels, dtype=np.int64),
        np.stack(target_images, axis=0).astype(np.float32),
        np.asarray(target_labels, dtype=np.int64),
    )


def _write_dataset(
    path: Path,
    *,
    images: np.ndarray,
    labels: np.ndarray | None,
) -> None:
    """Write a tensor dataset archive for pipeline smoke tests."""
    payload: dict[str, np.ndarray] = {"images": images}
    if labels is not None:
        payload["labels"] = labels
    np.savez_compressed(path, **payload)
