from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import umap
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)


def compute_metrics(true_labels: np.ndarray, pred_labels: np.ndarray) -> dict[str, float]:
    """Compute basic classification metrics."""
    # Keep the primary summary metrics minimal and JSON-friendly for reports
    # and notebook displays.
    return {
        "accuracy": float(accuracy_score(true_labels, pred_labels)),
        "macro_f1": float(f1_score(true_labels, pred_labels, average="macro")),
    }


def save_confusion_matrix_figure(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    output_path: Path,
    title: str,
) -> None:
    """Save confusion matrix heatmap figure."""
    fig, _ = plot_confusion_matrix(true_labels, pred_labels, title=title)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confusion_matrix(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
    title: str = "Confusion Matrix",
) -> tuple[Figure, Axes]:
    """Return a confusion matrix figure with counts drawn in each cell."""
    # Build the confusion matrix once, then annotate each cell so the saved
    # figure stays readable without interactive tooling.
    cm = confusion_matrix(true_labels, pred_labels, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(cm, cmap="Blues")
    fig.colorbar(image, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))

    threshold = cm.max() / 2 if cm.size > 0 else 0
    for row_index in range(cm.shape[0]):
        for col_index in range(cm.shape[1]):
            value = int(cm[row_index, col_index])
            text_color = "white" if value > threshold else "black"
            ax.text(
                col_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    fig.tight_layout()
    return fig, ax


def classification_report_text(
    true_labels: np.ndarray,
    pred_labels: np.ndarray,
) -> str:
    """Return a text classification report for notebook display or logging."""
    report = classification_report(
        true_labels,
        pred_labels,
        labels=list(range(10)),
        output_dict=False,
        zero_division=0,
    )
    if not isinstance(report, str):
        raise TypeError("classification_report must return a string")
    return report


def save_embedding_visualization(
    embeddings: np.ndarray,
    labels: np.ndarray,
    output_path: Path,
    title: str = "Target Embeddings (UMAP)",
    legend_title: str = "Digit",
    max_points: int = 5000,
) -> None:
    """Project embeddings to 2D with UMAP and save a scatter plot.

    Args:
        embeddings: Array of shape ``[num_samples, embedding_dim]``.
        labels: Label array aligned with ``embeddings``.
        output_path: Figure path to write.
        title: Plot title.
        legend_title: Legend title shown next to label colors.
        max_points: Maximum number of points to visualize.
    """
    fig, _ = plot_embedding_visualization(
        embeddings=embeddings,
        labels=labels,
        title=title,
        legend_title=legend_title,
        max_points=max_points,
        random_state=42,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_embedding_visualization(
    embeddings: np.ndarray,
    labels: np.ndarray,
    title: str = "Target Embeddings (UMAP)",
    legend_title: str = "Digit",
    max_points: int = 5000,
    random_state: int = 42,
) -> tuple[Figure, Axes]:
    """Project embeddings to 2D with UMAP and return a scatter plot figure.

    Args:
        embeddings: Array of shape ``[num_samples, embedding_dim]``.
        labels: Label array aligned with ``embeddings``.
        title: Plot title.
        legend_title: Legend title shown next to label colors.
        max_points: Maximum number of points to visualize.
        random_state: Random seed for subsampling and UMAP.

    Returns:
        A Matplotlib figure and axes containing the embedding scatter plot.
    """
    # Normalize and validate plotting inputs before optional subsampling and
    # UMAP projection.
    embeddings_array = np.asarray(embeddings, dtype=np.float32)
    labels_array = np.asarray(labels)
    if embeddings_array.ndim != 2:
        raise ValueError("embeddings must be a 2D array")
    if labels_array.shape[0] != embeddings_array.shape[0]:
        raise ValueError("labels length must match embeddings rows")

    if embeddings_array.shape[0] > max_points:
        # Subsample large embedding sets so figure generation stays fast and the
        # scatter plot remains legible.
        selected_indices = np.random.default_rng(random_state).choice(
            embeddings_array.shape[0],
            size=max_points,
            replace=False,
        )
        embeddings_array = embeddings_array[selected_indices]
        labels_array = labels_array[selected_indices]

    # Project high-dimensional embeddings to 2D only for visualization; the
    # actual clustering still happens in the original embedding space.
    projection = np.asarray(
        umap.UMAP(n_components=2, random_state=random_state).fit_transform(
            embeddings_array
        ),
        dtype=np.float32,
    )

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(
        projection[:, 0],
        projection[:, 1],
        c=labels_array,
        s=6,
        cmap="tab10",
        alpha=0.7,
    )
    ax.set_title(title)
    ax.set_xlabel("UMAP-1")
    ax.set_ylabel("UMAP-2")
    legend = ax.legend(*scatter.legend_elements(), title=legend_title)
    ax.add_artist(legend)
    fig.tight_layout()
    return fig, ax
