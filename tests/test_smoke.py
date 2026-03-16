from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset

from src.label_correction import correct_pseudo_labels
from src.pseudo_label import generate_pseudo_labels
from src.data import PseudoLabelDataModule, TensorFileDataset
from src.run_pipeline import PipelineConfig, run_pipeline
from src.utils import ensure_output_dirs
from examples.common import build_balanced_seed_subset


def test_output_dirs_created(tmp_path: Path) -> None:
    paths = ensure_output_dirs(tmp_path / "outputs")
    assert paths["models"].exists()
    assert paths["labels"].exists()
    assert paths["metrics"].exists()
    assert paths["figures"].exists()


def test_run_pipeline_import_smoke() -> None:
    from src import run_pipeline

    assert callable(run_pipeline.run_pipeline)


def test_small_seed_runner_import_smoke() -> None:
    import examples.mnist_small_seed_example as runner

    assert callable(runner.main)


def test_mnist_example_import_smoke() -> None:
    import examples.mnist_example as runner

    assert callable(runner.main)


def test_cifar10_example_import_smoke() -> None:
    import examples.cifar10_example as runner

    assert callable(runner.main)


def test_cifar10_example_parse_args_smoke(monkeypatch) -> None:
    import examples.cifar10_example as runner

    monkeypatch.setattr(
        "sys.argv",
        ["examples.cifar10_example"],
    )
    args = runner.parse_args()

    assert args.data_dir == Path("data")
    assert args.model_factory_path == runner.DEFAULT_MODEL_FACTORY_PATH
    assert args.seed_sample_count is None


def test_cifar10_model_factory_smoke() -> None:
    from examples.cifar_models import create_wide_resnet_28_2

    model = create_wide_resnet_28_2(num_classes=10, sample_shape=(3, 32, 32))
    embeddings, logits = model(torch.zeros((2, 3, 32, 32), dtype=torch.float32))

    assert embeddings.shape == (2, 128)
    assert logits.shape == (2, 10)


def test_tensor_file_dataset_smoke(tmp_path: Path) -> None:
    dataset_path = tmp_path / "seed_dataset.npz"
    np.savez_compressed(
        dataset_path,
        images=np.arange(32, dtype=np.float32).reshape(4, 1, 4, 2),
        labels=np.array([0, 1, 2, 3], dtype=np.int64),
    )

    dataset = TensorFileDataset(dataset_path)

    image, label = dataset[0]
    assert len(dataset) == 4
    assert image.shape == (1, 4, 2)
    assert int(label) == 0


def test_build_balanced_seed_subset_returns_balanced_count() -> None:
    images = torch.zeros((100, 1, 2, 2), dtype=torch.float32)
    labels = torch.repeat_interleave(torch.arange(10, dtype=torch.long), 10)
    dataset = TensorDataset(images, labels)

    subset = build_balanced_seed_subset(
        dataset,
        sample_count=50,
        seed=42,
    )
    subset_labels = np.asarray([int(subset[index][1]) for index in range(len(subset))])
    label_counts = np.bincount(subset_labels, minlength=10)

    assert len(subset) == 50
    assert label_counts.tolist() == [5] * 10


def test_pseudo_label_smoke() -> None:
    rng = np.random.default_rng(42)
    seed_embeddings = rng.normal(size=(200, 8)).astype(np.float32)
    seed_labels = np.repeat(np.arange(10), 20)
    target_embeddings = rng.normal(size=(300, 8)).astype(np.float32)

    result = generate_pseudo_labels(
        seed_embeddings=seed_embeddings,
        target_embeddings=target_embeddings,
        seed_labels=seed_labels,
    )

    assert result.hard_labels.shape == (300,)
    assert result.confidences.shape == (300,)
    assert result.cluster_ids.shape == (300,)
    assert len(result.cluster_to_class) == 10


def test_label_correction_smoke() -> None:
    rng = np.random.default_rng(42)
    seed_embeddings = rng.normal(size=(100, 8)).astype(np.float32)
    seed_labels = np.repeat(np.arange(10), 10)
    target_embeddings = rng.normal(size=(120, 8)).astype(np.float32)
    pseudo_labels = rng.integers(0, 10, size=120, dtype=np.int64)
    classifier_logits = rng.normal(size=(120, 10)).astype(np.float32)

    result = correct_pseudo_labels(
        target_embeddings=target_embeddings,
        pseudo_labels=pseudo_labels,
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        classifier_logits=classifier_logits,
    )

    assert result.corrected_labels.shape == (120,)
    assert result.changed_mask.shape == (120,)
    assert result.classifier_knn_agreement_mask.shape == (120,)


def test_label_correction_can_disable_knn_agreement() -> None:
    seed_embeddings = np.array([[0.0, 0.0]], dtype=np.float32)
    seed_labels = np.array([0], dtype=np.int64)
    target_embeddings = np.array([[0.0, 0.0]], dtype=np.float32)
    pseudo_labels = np.array([0], dtype=np.int64)
    classifier_logits = np.array([[-5.0, 5.0]], dtype=np.float32)

    result = correct_pseudo_labels(
        target_embeddings=target_embeddings,
        pseudo_labels=pseudo_labels,
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        classifier_logits=classifier_logits,
        high_confidence_threshold=0.0,
        use_knn_agreement=False,
    )

    assert result.corrected_labels.tolist() == [1]
    assert result.changed_mask.tolist() == [True]
    assert result.classifier_knn_agreement_mask.tolist() == [True]


def test_data_module_applies_train_and_joint_transforms_only() -> None:
    images = torch.arange(24, dtype=torch.float32).reshape(6, 1, 2, 2)
    labels = torch.arange(6, dtype=torch.long) % 3
    seed_dataset = TensorDataset(images.clone(), labels.clone())
    inference_dataset = TensorDataset(images.clone() + 100.0, labels.clone())

    dm = PseudoLabelDataModule(
        seed_dataset=seed_dataset,
        inference_dataset=inference_dataset,
        val_ratio=0.33,
        batch_size=16,
        seed=42,
        train_transform=lambda image: image + 1.0,
        joint_transform=lambda image: image + 2.0,
    )

    raw_train_image = dm.seed_train_dataset[0][0]
    raw_val_image = dm.seed_val_dataset[0][0]

    train_images, _, _, _ = next(iter(dm.train_dataloader(shuffle=False)))
    val_images, _, _, _ = next(iter(dm.val_dataloader()))

    assert torch.equal(train_images[0], raw_train_image + 1.0)
    assert torch.equal(val_images[0], raw_val_image)

    pseudo_labels = np.zeros(len(inference_dataset), dtype=np.int64)
    dm.set_pseudo_labels(pseudo_labels)
    joint_images, _, _, _ = next(iter(dm.joint_dataloader(shuffle=False)))

    expected_seed_joint = raw_train_image + 2.0
    expected_pseudo_joint = dm.pseudo_dataset[0][0] + 2.0

    assert torch.equal(joint_images[0], expected_seed_joint)
    assert torch.equal(joint_images[len(dm.seed_train_dataset)], expected_pseudo_joint)


def test_data_module_joint_dataloader_masks_seed_train_and_pseudo_sets() -> None:
    images = torch.arange(24, dtype=torch.float32).reshape(6, 1, 2, 2)
    labels = torch.arange(6, dtype=torch.long) % 3
    seed_dataset = TensorDataset(images.clone(), labels.clone())
    inference_dataset = TensorDataset(images.clone() + 100.0, labels.clone())

    dm = PseudoLabelDataModule(
        seed_dataset=seed_dataset,
        inference_dataset=inference_dataset,
        val_ratio=0.33,
        batch_size=16,
        seed=42,
    )
    dm.set_pseudo_labels(np.zeros(len(inference_dataset), dtype=np.int64))

    seed_train_mask = np.array([True, False, True, False], dtype=bool)
    pseudo_mask = np.array([False, True, False, True, False, False], dtype=bool)

    joint_images, _, _, joint_indices = next(
        iter(
            dm.joint_dataloader(
                shuffle=False,
                seed_train_mask=seed_train_mask,
                pseudo_mask=pseudo_mask,
            )
        )
    )

    expected_seed_indices = [
        int(dm.seed_train_dataset[index][3])
        for index in np.flatnonzero(seed_train_mask)
    ]
    expected_pseudo_indices = [
        int(dm.pseudo_dataset[index][3])
        for index in np.flatnonzero(pseudo_mask)
    ]

    assert joint_images.shape[0] == 4
    assert joint_indices.tolist() == expected_seed_indices + expected_pseudo_indices


def test_run_pipeline_uses_final_model_embeddings_for_final_visualization(
    monkeypatch, tmp_path: Path
) -> None:
    class DummyModel(nn.Module):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name
            self.weight = nn.Parameter(torch.zeros(1))

        def forward(
            self, inputs: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            batch_size = int(inputs.shape[0])
            embeddings = torch.zeros((batch_size, 2), dtype=torch.float32)
            logits = torch.zeros((batch_size, 2), dtype=torch.float32)
            return embeddings, logits

    initial_model = DummyModel("initial")
    final_model = DummyModel("final")
    seed_embeddings = np.full((4, 2), 1.0, dtype=np.float32)
    initial_target_embeddings = np.full((4, 2), 2.0, dtype=np.float32)
    final_target_embeddings = np.full((4, 2), 3.0, dtype=np.float32)
    saved_visualizations: dict[str, np.ndarray] = {}

    def fake_create_model(
        *,
        num_classes: int,
        sample_shape: tuple[int, ...],
    ) -> nn.Module:
        assert num_classes == 2
        assert sample_shape == (1, 2, 2)
        return initial_model

    def fake_train_model(**kwargs) -> nn.Module:
        return kwargs["model"]

    def fake_extract_embeddings(
        model: nn.Module,
        data_loader,
        device: torch.device,
        return_targets: bool = False,
    ):
        del data_loader, device
        if return_targets:
            raise AssertionError("run_pipeline should not request targets here")
        if model is initial_model:
            if fake_extract_embeddings.call_count == 0:
                fake_extract_embeddings.call_count += 1
                return seed_embeddings, np.zeros((4, 2), dtype=np.float32)
            fake_extract_embeddings.call_count += 1
            return initial_target_embeddings, np.zeros((4, 2), dtype=np.float32)
        if model is final_model:
            fake_extract_embeddings.call_count += 1
            return final_target_embeddings, np.zeros((4, 2), dtype=np.float32)
        raise AssertionError("Unexpected model passed to extract_embeddings")

    fake_extract_embeddings.call_count = 0

    def fake_generate_pseudo_labels(**kwargs):
        np.testing.assert_array_equal(kwargs["target_embeddings"], initial_target_embeddings)
        return SimpleNamespace(
            hard_labels=np.array([0, 1, 0, 1], dtype=np.int64),
            confidences=np.array([0.9, 0.8, 0.85, 0.95], dtype=np.float32),
            cluster_ids=np.array([0, 1, 0, 1], dtype=np.int64),
            cluster_to_class={0: 0, 1: 1},
        )

    def fake_run_iterative_bootstrap(**kwargs):
        assert kwargs["knn_k"] == 3
        assert kwargs["knn_min_vote_ratio"] == 0.2
        assert kwargs["use_knn_agreement"] is False
        return SimpleNamespace(
            final_model=final_model,
            final_labels=np.array([1, 1, 0, 1], dtype=np.int64),
            final_confidences=np.array([0.91, 0.92, 0.93, 0.94], dtype=np.float32),
            changed_from_initial_mask=np.array([True, False, False, False], dtype=bool),
            iteration_history=[],
            stability_summary={},
        )

    def fake_save_embedding_visualization(
        embeddings: np.ndarray,
        labels: np.ndarray,
        output_path: Path,
        title: str = "Target Embeddings (UMAP)",
        legend_title: str = "Class",
        max_points: int = 5000,
    ) -> None:
        del labels, title, legend_title, max_points
        saved_visualizations[output_path.name] = np.asarray(embeddings)

    monkeypatch.setattr("src.run_pipeline.create_model", fake_create_model)
    monkeypatch.setattr("src.run_pipeline.train_model", fake_train_model)
    monkeypatch.setattr("src.run_pipeline.extract_embeddings", fake_extract_embeddings)
    monkeypatch.setattr("src.run_pipeline.generate_pseudo_labels", fake_generate_pseudo_labels)
    monkeypatch.setattr(
        "src.run_pipeline.run_iterative_bootstrap",
        fake_run_iterative_bootstrap,
    )
    monkeypatch.setattr(
        "src.run_pipeline.save_embedding_visualization",
        fake_save_embedding_visualization,
    )

    images = torch.zeros((4, 1, 2, 2), dtype=torch.float32)
    seed_labels = torch.tensor([0, 1, 0, 1], dtype=torch.long)
    target_labels = torch.full((4,), -1, dtype=torch.long)
    config = PipelineConfig(
        seed_dataset=TensorDataset(images, seed_labels),
        target_dataset=TensorDataset(images.clone(), target_labels),
        output_dir=tmp_path / "outputs",
        batch_size=2,
        max_epochs=1,
        early_stop_patience=1,
        iterative_bootstrap=True,
        bootstrap_iterations=1,
        knn_k=3,
        knn_min_vote_ratio=0.2,
        use_knn_agreement=False,
        bootstrap_epochs=1,
        bootstrap_patience=1,
    )

    run_pipeline(config)

    np.testing.assert_array_equal(
        saved_visualizations["initial_target_labels_umap.png"],
        initial_target_embeddings,
    )
    np.testing.assert_array_equal(
        saved_visualizations["final_target_labels_umap.png"],
        final_target_embeddings,
    )
