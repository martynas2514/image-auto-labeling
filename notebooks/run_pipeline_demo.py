import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    import json
    import logging
    from pathlib import Path
    import sys

    import marimo as mo
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    def _find_project_root(start: Path) -> Path | None:
        for candidate in [start, *start.parents]:
            if (candidate / "src").is_dir() and (candidate / "AGENTS.md").is_file():
                return candidate
        return None

    project_root = _find_project_root(Path.cwd())
    if project_root is None:
        raise RuntimeError(
            "Could not find project root. Start marimo from the repository root "
            "or update path resolution in this notebook."
        )
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.evaluation import (
        classification_report_text,
        compute_metrics,
        plot_confusion_matrix,
        save_confusion_matrix_figure,
        save_embedding_visualization,
    )
    from src.run_pipeline import PipelineConfig, run_pipeline
    from src.train_embedder import extract_embeddings

    return (
        DataLoader,
        PipelineConfig,
        classification_report_text,
        compute_metrics,
        datasets,
        extract_embeddings,
        json,
        logging,
        mo,
        plot_confusion_matrix,
        project_root,
        run_pipeline,
        save_confusion_matrix_figure,
        save_embedding_visualization,
        torch,
        transforms,
    )


@app.cell
def _(mo):
    mo.md("""
    # Run Pipeline Demo

    This marimo notebook builds the MNIST seed and target datasets
    explicitly, runs `src.run_pipeline.run_pipeline`, and then shows the
    saved diagnostics and artifact paths.
    """)
    return


@app.cell
def _(logging):
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        force=True,
    )
    return


@app.cell
def _(PipelineConfig, datasets, project_root, transforms):
    data_dir = project_root / "data"
    output_dir = project_root / "outputs" / "notebook_run"
    image_transform = transforms.ToTensor()

    seed_dataset = datasets.MNIST(
        root=str(data_dir),
        train=False,
        download=True,
        transform=image_transform,
    )
    target_dataset = datasets.MNIST(
        root=str(data_dir),
        train=True,
        download=True,
        transform=image_transform,
    )

    config = PipelineConfig(
        data_dir=data_dir,
        output_dir=output_dir,
        seed_dataset=seed_dataset,
        target_dataset=target_dataset,
        seed_dataset_path=None,
        target_dataset_path=None,
        batch_size=256,
        max_epochs=40,
        early_stop_patience=4,
        early_stop_min_delta=1e-3,
        cross_entropy_smoothing=0.1,
        learning_rate=1e-3,
        optimizer_name="adam",
        val_ratio=0.2,

        seed=42,
        num_classes=None,
        iterative_bootstrap=True,
        bootstrap_iterations=10,
        pseudo_mask_threshold=0.5,
        correction_threshold=0.5,
        bootstrap_epochs=4,
        bootstrap_patience=1,
        bootstrap_min_delta=1e-3,
        bootstrap_lr=5e-4,
        bootstrap_optimizer="SGD",
    )
    return config, output_dir, seed_dataset, target_dataset


@app.cell
def _(config, mo, output_dir, seed_dataset, target_dataset):
    mo.vstack(
        [
            mo.md("## Pipeline configuration"),
            {
                "seed_samples": len(seed_dataset),
                "target_samples": len(target_dataset),
                "output_dir": str(output_dir),
                "iterative_bootstrap": config.iterative_bootstrap,
                "max_epochs": config.max_epochs,
                "seed": config.seed,
            },
        ]
    )
    return


@app.cell
def _(config, run_pipeline):
    result = run_pipeline(config)
    return (result,)


@app.cell
def _(json, mo, result):
    diagnostics_path = result.output_dirs["metrics"] / "pipeline_diagnostics.json"
    with diagnostics_path.open("r", encoding="utf-8") as file:
        diagnostics = json.load(file)

    mo.vstack(
        [
            mo.md("## Diagnostics"),
            diagnostics,
        ]
    )
    return (diagnostics_path,)


@app.cell
def _(DataLoader, config, extract_embeddings, result, target_dataset, torch):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_loader = DataLoader(
        target_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
    )
    target_embeddings, _, target_true_labels = extract_embeddings(
        result.model,
        target_loader,
        device,
        return_targets=True,
    )
    return target_embeddings, target_true_labels


@app.cell
def _(
    classification_report_text,
    compute_metrics,
    result,
    save_confusion_matrix_figure,
    save_embedding_visualization,
    target_embeddings,
    target_true_labels,
):
    figures_dir = result.output_dirs["figures"]
    metrics_dir = result.output_dirs["metrics"]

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
    return final_metrics, final_report, initial_metrics, initial_report


@app.cell
def _(final_metrics, initial_metrics, mo):
    mo.vstack(
        [
            mo.md("## Evaluation metrics"),
            {
                "initial_labels": initial_metrics,
                "final_labels": final_metrics,
            },
        ]
    )
    return


@app.cell
def _(final_report, initial_report, mo):
    mo.vstack(
        [
            mo.md("## Classification reports"),
            mo.md(f"### Initial labels\n```text\n{initial_report}\n```"),
            mo.md(f"### Final labels\n```text\n{final_report}\n```"),
        ]
    )
    return


@app.cell
def _(mo, plot_confusion_matrix, result, target_true_labels):
    initial_fig, initial_ax = plot_confusion_matrix(
        target_true_labels,
        result.initial_labels,
        title="Initial Labels vs Ground Truth",
    )
    final_fig, final_ax = plot_confusion_matrix(
        target_true_labels,
        result.final_labels,
        title="Final Labels vs Ground Truth",
    )

    mo.vstack(
        [
            mo.md("## Confusion matrices"),
            mo.ui.matplotlib(initial_ax),
            mo.ui.matplotlib(final_ax),
        ]
    )
    return


@app.cell
def _(diagnostics_path, mo, result):
    figure_paths = {
        "initial_seed_labels": str(
            result.output_dirs["figures"] / "initial_seed_labels_umap.png"
        ),
        "initial_target_clusters": str(
            result.output_dirs["figures"] / "initial_target_clusters_umap.png"
        ),
        "final_target_labels": str(
            result.output_dirs["figures"] / "final_target_labels_umap.png"
        ),
        "target_ground_truth_labels": str(
            result.output_dirs["figures"] / "target_ground_truth_labels_umap.png"
        ),
        "confusion_initial_labels": str(
            result.output_dirs["figures"] / "confusion_initial_labels.png"
        ),
        "confusion_final_labels": str(
            result.output_dirs["figures"] / "confusion_final_labels.png"
        ),
    }
    artifact_paths = {
        "diagnostics": str(diagnostics_path),
        "model_checkpoint": str(result.model_checkpoint_path),
        "initial_labels": str(
            result.output_dirs["labels"] / "initial_pseudo_labels.npz"
        ),
        "final_labels": str(result.output_dirs["labels"] / "final_labels.npz"),
        "classification_report_initial": str(
            result.output_dirs["metrics"] / "classification_report_initial.txt"
        ),
        "classification_report_final": str(
            result.output_dirs["metrics"] / "classification_report_final.txt"
        ),
        **figure_paths,
    }

    mo.vstack(
        [
            mo.md("## Saved artifacts"),
            artifact_paths,
        ]
    )
    return


if __name__ == "__main__":
    app.run()
