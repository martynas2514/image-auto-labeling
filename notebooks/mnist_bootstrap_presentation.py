import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    from io import StringIO
    import logging
    from pathlib import Path
    import sys

    import marimo as mo
    import matplotlib.pyplot as plt
    import numpy as np
    import torch
    import umap
    from torchvision import datasets, transforms

    def find_project_root(start: Path) -> Path | None:
        for candidate in [start, *start.parents]:
            if (candidate / "src").is_dir() and (candidate / "AGENTS.md").is_file():
                return candidate
        return None

    project_root = find_project_root(Path.cwd())
    if project_root is None:
        raise RuntimeError(
            "Could not find project root. Start marimo from the repository root."
        )
    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))

    from src.bootstrap import run_iterative_bootstrap
    from src.data import PseudoLabelDataModule
    from src.evaluation import (
        classification_report_text,
        compute_metrics,
        plot_confusion_matrix,
        plot_embedding_visualization,
    )
    from src.pseudo_label import generate_pseudo_labels
    from src.model import create_model
    from src.train_embedder import extract_embeddings, train_model
    from src.utils import set_seed

    def choose_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    return (
        PseudoLabelDataModule,
        StringIO,
        choose_device,
        classification_report_text,
        compute_metrics,
        create_model,
        datasets,
        extract_embeddings,
        generate_pseudo_labels,
        logging,
        mo,
        np,
        plot_confusion_matrix,
        plot_embedding_visualization,
        plt,
        run_iterative_bootstrap,
        set_seed,
        sys,
        train_model,
        transforms,
        umap,
    )


@app.cell
def _(mo):
    mo.md("""
    # MNIST Bootstrap Presentation

    This notebook walks through the project step by step using the modules
    in `src/`, rather than calling `run_pipeline()` as a single black box.

    Module order:

    1. `src.data` prepares seed, validation, inference, and joint loaders
    2. `src.model` creates the embedder/classifier
    3. `src.train_embedder` trains the seed model and extracts embeddings
    4. `src.pseudo_label` clusters target embeddings and assigns pseudo-labels
    5. `src.bootstrap` and `src.label_correction` iteratively refine labels
    6. `src.evaluation` visualizes embeddings and evaluates initial vs final labels

    `MNIST train` ground-truth labels are used only in the final evaluation
    section.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 1: Load data with `src.data`

    We interpret MNIST exactly as required by the project:

    - `MNIST test` is the labeled seed split
    - `MNIST train` is the target split that receives pseudo-labels

    `PseudoLabelDataModule` wraps those datasets and gives us:

    - a seed-only training loader
    - a seed-only validation loader
    - a full seed loader for embedding extraction
    - a target inference loader
    - a joint loader for later bootstrap fine-tuning
    """)
    return


@app.cell
def _(PseudoLabelDataModule, choose_device, datasets, set_seed, transforms):
    set_seed(42)
    device = choose_device()

    seed_dataset = datasets.MNIST(
        root="data",
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    target_dataset = datasets.MNIST(
        root="data",
        train=True,
        download=True,
        transform=transforms.ToTensor(),
    )

    dm = PseudoLabelDataModule(
        seed_dataset=seed_dataset,
        inference_dataset=target_dataset,
        val_ratio=0.2,
        batch_size=256,
        seed=42,
    )
    return device, dm, seed_dataset, target_dataset


@app.cell
def _(device, dm, mo, seed_dataset, target_dataset):
    mo.vstack(
        [
            mo.md("### Data summary"),
            {
                "device": str(device),
                "seed_samples": len(seed_dataset),
                "seed_train_samples": len(dm.seed_train_dataset),
                "seed_val_samples": len(dm.seed_val_dataset),
                "target_samples": len(target_dataset),
            },
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 2: Create the model with `src.model`

    `create_model()` builds the small CNN used in this baseline. The model
    returns both:

    - an embedding vector
    - classifier logits
    """)
    return


@app.cell
def _(create_model, mo):
    seed_model = create_model(num_classes=10, sample_shape=(1, 28, 28))
    parameter_count = int(sum(parameter.numel() for parameter in seed_model.parameters()))

    mo.vstack(
        [
            mo.md("### Model summary"),
            {
                "model_type": type(seed_model).__name__,
                "parameter_count": parameter_count,
            },
        ]
    )
    return (seed_model,)


@app.cell
def _(mo):
    mo.md("""
    ## Step 3: Train the seed model with `src.train_embedder`

    `train_model()` trains only on the labeled seed split. No target labels
    are used here.
    """)
    return


@app.cell
def _(device, dm, seed_model, train_model):
    trained_seed_model = train_model(
        model=seed_model,
        train_loader=dm.train_dataloader(),
        val_loader=dm.val_dataloader(),
        device=device,
        max_epochs=40,
        early_stop_patience=4,
        early_stop_min_delta=1e-3,
        cross_entropy_smoothing=0.1,
        learning_rate=1e-3,
        optimizer_name="adam",
    )
    return (trained_seed_model,)


@app.cell
def _(mo):
    mo.md("""
    ## Step 4: Extract embeddings with `src.train_embedder`

    `extract_embeddings()` runs the trained model over both datasets and
    returns the embedding vectors used by the later clustering and
    correction stages.
    """)
    return


@app.cell
def _(device, dm, extract_embeddings, trained_seed_model):
    seed_embeddings, _, seed_labels = extract_embeddings(
        trained_seed_model,
        dm.seed_embedding_dataloader(),
        device,
        return_targets=True,
    )
    target_embeddings, _ = extract_embeddings(
        trained_seed_model,
        dm.inference_dataloader(),
        device,
    )
    return seed_embeddings, seed_labels, target_embeddings


@app.cell
def _(mo):
    mo.md("""
    ## Step 5: Generate initial pseudo-labels with `src.pseudo_label`

    `generate_pseudo_labels()`:

    - clusters target embeddings with KMeans
    - matches cluster centroids to seed-class centroids
    - returns initial class labels and confidence scores
    """)
    return


@app.cell
def _(
    generate_pseudo_labels,
    np,
    seed_embeddings,
    seed_labels,
    target_embeddings,
):
    pseudo_result = generate_pseudo_labels(
        seed_embeddings=seed_embeddings,
        target_embeddings=target_embeddings,
        seed_labels=seed_labels,
        num_clusters=int(np.unique(seed_labels).size),
        random_state=42,
    )
    return (pseudo_result,)


@app.cell
def _(mo, np, pseudo_result):
    cluster_counts = np.bincount(pseudo_result.cluster_ids, minlength=10)
    mo.vstack(
        [
            mo.md("### Initial pseudo-label summary"),
            {
                "mean_initial_confidence": float(np.mean(pseudo_result.confidences)),
                "cluster_counts": cluster_counts.tolist(),
                "cluster_to_class": pseudo_result.cluster_to_class,
            },
        ]
    )
    return


@app.cell
def _(mo, plot_embedding_visualization, pseudo_result, target_embeddings):

    label_figure, _ = plot_embedding_visualization(
        target_embeddings,
        pseudo_result.hard_labels,
        title="Target Embeddings (Initial Pseudo-labels)",
        legend_title="Label",
    )

    mo.vstack(
        [
            mo.md("### Initial embedding visualizations"),
            label_figure,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 6: Refine pseudo-labels with `src.bootstrap`

    `run_iterative_bootstrap()` fine-tunes the model on:

    - labeled seed samples
    - confident pseudo-labeled target samples

    Inside each iteration it calls `src.label_correction.correct_pseudo_labels()`,
    which only relabels samples when classifier and seed-kNN signals agree.
    """)
    return


@app.cell
def _(
    StringIO,
    device,
    dm,
    logging,
    pseudo_result,
    run_iterative_bootstrap,
    sys,
    trained_seed_model,
):
    dm.set_pseudo_labels(pseudo_result.hard_labels, pseudo_result.confidences)

    log_stream = StringIO()
    logger = logging.getLogger("mnist_bootstrap_presentation")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    stdout_handler = logging.StreamHandler(sys.stdout)
    stdout_handler.setFormatter(formatter)
    buffer_handler = logging.StreamHandler(log_stream)
    buffer_handler.setFormatter(formatter)
    logger.addHandler(stdout_handler)
    logger.addHandler(buffer_handler)

    iterative_result = run_iterative_bootstrap(
        dm=dm,
        seed_model=trained_seed_model,
        device=device,
        max_iterations=15,
        pseudo_mask_threshold=0.8,
        correction_high_confidence_threshold=0.5,
        finetune_max_epochs=4,
        finetune_early_stop_patience=1,
        finetune_early_stop_min_delta=1e-3,
        finetune_learning_rate=5e-4,
        finetune_optimizer_name="SGD",
        logger=logger,
        log_progress=True,
    )

    for handler in logger.handlers:
        handler.flush()
    log_output = log_stream.getvalue().strip()
    logger.handlers.clear()
    return iterative_result, log_output


@app.cell
def _(iterative_result, log_output, mo, np):
    correction_summary = {
        "changed_from_initial": int(iterative_result.changed_from_initial_mask.sum()),
        "changed_last_iteration": int(iterative_result.last_changed_mask.sum()),
        "mean_final_confidence": float(np.mean(iterative_result.final_confidences)),
        "iteration_history": iterative_result.iteration_history,
        "stability_summary": iterative_result.stability_summary,
    }

    mo.vstack(
        [
            mo.md("### Bootstrap summary"),
            correction_summary,
            mo.md("### Bootstrap logs"),
            mo.md(f"```text\n{log_output}\n```"),
        ]
    )
    return


@app.cell
def _(device, dm, extract_embeddings, iterative_result):
    final_target_embeddings, _ = extract_embeddings(
        iterative_result.final_model,
        dm.inference_dataloader(),
        device,
    )
    return (final_target_embeddings,)


@app.cell
def _(
    final_target_embeddings,
    iterative_result,
    mo,
    plot_embedding_visualization,
):
    final_figure, _ = plot_embedding_visualization(
        final_target_embeddings,
        iterative_result.final_labels,
        title="Target Embeddings (Final Labels)",
        legend_title="Label",
    )
    mo.vstack(
        [
            mo.md("### Final embedding visualization"),
            final_figure,
        ]
    )
    return


@app.cell
def _(mo):
    mo.md("""
    ## Step 7: Final evaluation with `src.evaluation`

    Only in this final section do we use `MNIST train` ground-truth labels.
    We compare:

    - initial pseudo-labels from clustering
    - final labels after iterative bootstrap
    """)
    return


@app.cell
def _(np, target_dataset):
    target_true_labels = np.asarray(target_dataset.targets, dtype=np.int64)
    return (target_true_labels,)


@app.cell
def _(
    classification_report_text,
    compute_metrics,
    iterative_result,
    pseudo_result,
    target_true_labels,
):
    before_metrics = compute_metrics(target_true_labels, pseudo_result.hard_labels)
    after_metrics = compute_metrics(target_true_labels, iterative_result.final_labels)
    initial_report = classification_report_text(
        target_true_labels,
        pseudo_result.hard_labels,
    )
    final_report = classification_report_text(
        target_true_labels,
        iterative_result.final_labels,
    )
    return after_metrics, before_metrics, final_report, initial_report


@app.cell
def _(after_metrics, before_metrics, mo):
    mo.vstack(
        [
            mo.md("### Metrics"),
            {
                "before_correction": before_metrics,
                "after_correction": after_metrics,
            },
        ]
    )
    return


@app.cell
def _(final_report, initial_report, mo):
    mo.vstack(
        [
            mo.md("### Classification reports"),
            mo.md(f"#### Initial labels\n```text\n{initial_report}\n```"),
            mo.md(f"#### Final labels\n```text\n{final_report}\n```"),
        ]
    )
    return


@app.cell
def _(
    iterative_result,
    mo,
    plot_confusion_matrix,
    pseudo_result,
    target_true_labels,
):
    confusion_before_figure, _ = plot_confusion_matrix(
        target_true_labels,
        pseudo_result.hard_labels,
        title="Initial Labels vs Ground Truth",
    )
    confusion_after_figure, _ = plot_confusion_matrix(
        target_true_labels,
        iterative_result.final_labels,
        title="Final Labels vs Ground Truth",
    )

    mo.vstack(
        [
            mo.md("### Confusion matrices"),
            confusion_before_figure,
            confusion_after_figure,
        ]
    )
    return


@app.cell
def _(final_target_embeddings, np, umap):
    embedding_projection = umap.UMAP(
        n_components=2,
        random_state=42,
    ).fit_transform(np.asarray(final_target_embeddings, dtype=np.float32))
    return (embedding_projection,)


@app.cell
def _(mo):
    layer_selector = mo.ui.dropdown(
        options=[
            "Initial clusters",
            "Initial pseudo-labels",
            "Final labels",
            "Ground truth",
            "Final confidence",
            "Error map",
        ],
        value="Final labels",
        label="Color layer",
    )
    min_conf_slider = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.01,
        value=0.0,
        label="Min confidence",
    )
    max_conf_slider = mo.ui.slider(
        start=0.0,
        stop=1.0,
        step=0.01,
        value=1.0,
        label="Max confidence",
    )
    return layer_selector, max_conf_slider, min_conf_slider


@app.cell
def _(mo):
    mo.md("""
    ### Interactive embedding explorer

    Use the layer selector to recolor the same UMAP projection. The
    confidence sliders define the subset preview below, so you can inspect
    low-confidence or high-confidence samples directly.
    """)
    return


@app.cell
def _(
    embedding_projection,
    iterative_result,
    layer_selector,
    max_conf_slider,
    min_conf_slider,
    mo,
    np,
    pseudo_result,
    target_true_labels,
):
    import pandas as pd
    import plotly.express as px
    import plotly.graph_objects as go

    min_confidence = min(min_conf_slider.value, max_conf_slider.value)
    max_confidence = max(min_conf_slider.value, max_conf_slider.value)

    plot_df = pd.DataFrame(
        {
            "sample_index": np.arange(len(target_true_labels), dtype=int),
            "umap_1": embedding_projection[:, 0],
            "umap_2": embedding_projection[:, 1],
            "true_label": target_true_labels,
            "initial_label": pseudo_result.hard_labels,
            "final_label": iterative_result.final_labels,
            "final_confidence": iterative_result.final_confidences,
        }
    )

    confidence_mask = (
        (plot_df["final_confidence"] >= min_confidence)
        & (plot_df["final_confidence"] <= max_confidence)
    )
    filtered_df = plot_df.loc[confidence_mask].reset_index(drop=True).copy()

    layer_key = layer_selector.value

    if layer_key == "Initial clusters":
        values = pseudo_result.cluster_ids[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Initial Clusters"
        color_label = "Cluster"
        palette = px.colors.qualitative.T10
        unique_vals = sorted(np.unique(values))
        color_map = {value: palette[i % len(palette)] for i, value in enumerate(unique_vals)}
        marker_colors = [color_map[value] for value in values]

    elif layer_key == "Initial pseudo-labels":
        values = pseudo_result.hard_labels[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Initial Pseudo-labels"
        color_label = "Initial label"
        palette = px.colors.qualitative.T10
        unique_vals = sorted(np.unique(values))
        color_map = {value: palette[i % len(palette)] for i, value in enumerate(unique_vals)}
        marker_colors = [color_map[value] for value in values]

    elif layer_key == "Ground truth":
        values = target_true_labels[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Ground Truth"
        color_label = "True label"
        palette = px.colors.qualitative.T10
        unique_vals = sorted(np.unique(values))
        color_map = {value: palette[i % len(palette)] for i, value in enumerate(unique_vals)}
        marker_colors = [color_map[value] for value in values]

    elif layer_key == "Final confidence":
        values = iterative_result.final_confidences[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Final Confidence"
        color_label = "Confidence"
        marker_colors = values

    elif layer_key == "Error map":
        values = (
            iterative_result.final_labels != target_true_labels
        )[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Error Map"
        color_label = "Error"
        marker_colors = np.where(values, "red", "steelblue")

    else:
        values = iterative_result.final_labels[confidence_mask.to_numpy()]
        title = "Embedding Explorer: Final Labels"
        color_label = "Final label"
        palette = px.colors.qualitative.T10
        unique_vals = sorted(np.unique(values))
        color_map = {value: palette[i % len(palette)] for i, value in enumerate(unique_vals)}
        marker_colors = [color_map[value] for value in values]

    fig = go.Figure()

    scatter_kwargs = {
        "x": filtered_df["umap_1"],
        "y": filtered_df["umap_2"],
        "mode": "markers",
        "customdata": filtered_df[
            ["sample_index", "true_label", "initial_label", "final_label", "final_confidence"]
        ].to_numpy(),
        "hovertemplate": (
            "sample_index=%{customdata[0]}<br>"
            "true_label=%{customdata[1]}<br>"
            "initial_label=%{customdata[2]}<br>"
            "final_label=%{customdata[3]}<br>"
            "confidence=%{customdata[4]:.3f}"
            "<extra></extra>"
        ),
        "marker": {
            "size": 8,
            "opacity": 0.85,
            "color": marker_colors,
        },
    }

    if layer_key == "Final confidence":
        scatter_kwargs["marker"]["colorscale"] = "Viridis"
        scatter_kwargs["marker"]["showscale"] = True
        scatter_kwargs["marker"]["colorbar"] = {"title": color_label}

    fig.add_trace(go.Scattergl(**scatter_kwargs))

    fig.update_layout(
        title=title,
        xaxis_title="UMAP-1",
        yaxis_title="UMAP-2",
        dragmode="lasso",
        height=650,
    )

    embedding_plot = mo.ui.plotly(fig)

    mo.vstack(
        [
            layer_selector,
            min_conf_slider,
            max_conf_slider,
            embedding_plot,
        ]
    )
    return embedding_plot, filtered_df, pd


@app.cell
def _(embedding_plot, filtered_df, np, pd):
    selected_value = embedding_plot.value

    if selected_value is None or len(selected_value) == 0:
        selected_rows = filtered_df.iloc[:0].copy()
    else:
        extracted_sample_indices = []

        for point in selected_value:
            if "sample_index" in point:
                extracted_sample_indices.append(int(point["sample_index"]))
            elif "customdata" in point and point["customdata"] is not None:
                extracted_sample_indices.append(int(point["customdata"][0]))
            elif "pointIndex" in point:
                extracted_sample_indices.append(
                    int(filtered_df.iloc[int(point["pointIndex"])]["sample_index"])
                )
            elif "pointNumber" in point:
                extracted_sample_indices.append(
                    int(filtered_df.iloc[int(point["pointNumber"])]["sample_index"])
                )
            else:
                raise KeyError(f"Unknown point format: {point}")

        selected_indices = np.asarray(extracted_sample_indices, dtype=int)
        selected_rows = (
            pd.DataFrame({"sample_index": selected_indices})
            .merge(filtered_df, on="sample_index", how="left")
        )

    selected_indices = selected_rows["sample_index"].to_numpy(dtype=int)

    {
        "selected_count": int(len(selected_indices)),
        "selected_indices_preview": selected_indices[:10].tolist(),
        "selected_value_preview": selected_value[:2] if selected_value else [],
    }
    return (selected_indices,)


@app.cell
def _(
    iterative_result,
    mo,
    plt,
    pseudo_result,
    selected_indices,
    target_dataset,
    target_true_labels,
):
    preview_indices = selected_indices[:5]

    preview_summary = [
        {
            "index": int(index),
            "true_label": int(target_true_labels[index]),
            "initial_label": int(pseudo_result.hard_labels[index]),
            "final_label": int(iterative_result.final_labels[index]),
            "confidence": float(iterative_result.final_confidences[index]),
        }
        for index in preview_indices
    ]

    if len(preview_indices) == 0:
        preview_output = mo.vstack(
            [
                mo.md("#### Selected sample preview"),
                mo.md("Use lasso or box select on the Plotly chart."),
            ]
        )
    else:
        fig_preview, axes = plt.subplots(
            1,
            len(preview_indices),
            figsize=(3 * len(preview_indices), 3),
        )

        if len(preview_indices) == 1:
            axes = [axes]

        for ax, idx in zip(axes, preview_indices):
            image, _ = target_dataset[int(idx)]
            ax.imshow(image.squeeze().numpy(), cmap="gray")
            ax.set_title(
                f"idx={int(idx)}\n"
                f"true={int(target_true_labels[idx])} "
                f"pred={int(iterative_result.final_labels[idx])}\n"
                f"conf={float(iterative_result.final_confidences[idx]):.2f}",
                fontsize=8,
            )
            ax.axis("off")

        fig_preview.tight_layout()

        preview_output = mo.vstack(
            [
                mo.md("#### Selected sample preview"),
                preview_summary,
                fig_preview,
            ]
        )

    preview_output
    return


if __name__ == "__main__":
    app.run()
