"""Generate pseudo-labels by clustering target embeddings with KMeans."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.special import softmax
from sklearn.cluster import KMeans

DEFAULT_NUM_CLUSTERS = 10
DEFAULT_RANDOM_STATE = 42


@dataclass(frozen=True)
class PseudoLabelResult:
    """Store pseudo-label outputs and clustering metadata."""

    hard_labels: np.ndarray
    confidences: np.ndarray
    cluster_ids: np.ndarray
    cluster_to_class: dict[int, int]
    cluster_centroids: np.ndarray


def generate_pseudo_labels(
    seed_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    seed_labels: np.ndarray,
    num_clusters: int = DEFAULT_NUM_CLUSTERS,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> PseudoLabelResult:
    """Generate pseudo-labels for target embeddings with KMeans.

    The procedure is:
    1. Fit KMeans on the unlabeled target embeddings.
    2. Compute one centroid per labeled seed class.
    3. Match target-cluster centroids to seed-class centroids.
    4. Convert each target cluster id into a semantic class label.
    5. Estimate a distance-based confidence for each assigned label.

    Args:
        seed_embeddings: Embeddings from labeled seed samples.
        target_embeddings: Embeddings from unlabeled target samples.
        seed_labels: Seed labels aligned with ``seed_embeddings``.
        num_clusters: Number of KMeans clusters to fit on target embeddings.
        random_state: Random seed passed to KMeans.

    Returns:
        Pseudo-labels, per-sample confidences, and clustering metadata.
    """
    # Normalize the raw inputs once so every downstream step sees
    # consistent float arrays with shape [num_samples, embedding_dim].
    seed_embeddings_array = _normalize_embedding_array(
        "seed_embeddings",
        seed_embeddings,
    )
    target_embeddings_array = _normalize_embedding_array(
        "target_embeddings",
        target_embeddings,
    )

    # Validate the basic clustering assumptions before running KMeans:
    # same embedding dimension for seed/target and enough target samples.
    _validate_inputs(
        seed_embeddings=seed_embeddings_array,
        target_embeddings=target_embeddings_array,
        num_clusters=num_clusters,
    )

    # Seed labels are the only supervised signal available here.
    # We validate their shape and then summarize each digit class with
    # a single centroid in embedding space.
    seed_labels_array = _normalize_seed_labels(
        seed_embeddings=seed_embeddings_array,
        seed_labels=seed_labels,
    )
    seed_class_centroids = _compute_class_centroids(
        seed_embeddings=seed_embeddings_array,
        seed_labels=seed_labels_array,
        num_classes=num_clusters,
    )

    # Run KMeans only on the unlabeled target embeddings. This gives each
    # target sample an anonymous cluster id and a centroid for each cluster.
    cluster_ids, cluster_centroids = _fit_target_kmeans(
        target_embeddings=target_embeddings_array,
        num_clusters=num_clusters,
        random_state=random_state,
    )

    # Convert anonymous KMeans cluster ids into semantic digit classes by
    # matching target-cluster centroids to labeled seed-class centroids.
    cluster_to_class = _build_cluster_to_class_map(
        cluster_centroids=cluster_centroids,
        class_centroids=seed_class_centroids,
    )

    # Every target sample inherits the digit class assigned to its cluster.
    hard_labels = _assign_class_labels(
        cluster_ids=cluster_ids,
        cluster_to_class=cluster_to_class,
    )

    # Confidence is estimated independently from the hard assignment by
    # comparing each target embedding to all seed-class centroids.
    confidences = _compute_confidences(
        target_embeddings=target_embeddings_array,
        class_centroids=seed_class_centroids,
        hard_labels=hard_labels,
    )

    return PseudoLabelResult(
        hard_labels=hard_labels,
        confidences=confidences,
        cluster_ids=cluster_ids,
        cluster_to_class=cluster_to_class,
        cluster_centroids=cluster_centroids,
    )


def _normalize_embedding_array(name: str, values: np.ndarray) -> np.ndarray:
    """Convert embeddings to a 2D float32 NumPy array."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return array


def _validate_inputs(
    seed_embeddings: np.ndarray,
    target_embeddings: np.ndarray,
    num_clusters: int,
) -> None:
    """Validate embedding arrays and clustering configuration."""
    if num_clusters < 1:
        raise ValueError("num_clusters must be >= 1")
    if seed_embeddings.shape[1] != target_embeddings.shape[1]:
        raise ValueError("seed_embeddings and target_embeddings must share feature dim")
    if target_embeddings.shape[0] < num_clusters:
        raise ValueError("target_embeddings must contain at least num_clusters samples")


def _normalize_seed_labels(
    seed_embeddings: np.ndarray,
    seed_labels: np.ndarray,
) -> np.ndarray:
    """Validate and normalize the seed label array."""
    resolved_array = np.asarray(seed_labels, dtype=np.int64).reshape(-1)
    if resolved_array.shape[0] != seed_embeddings.shape[0]:
        raise ValueError(
            "seed labels count must match seed_embeddings rows "
            f"({resolved_array.shape[0]} != {seed_embeddings.shape[0]})"
        )
    return resolved_array


def _fit_target_kmeans(
    target_embeddings: np.ndarray,
    num_clusters: int,
    random_state: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit KMeans on target embeddings and return ids and centroids."""
    kmeans = KMeans(
        n_clusters=num_clusters,
        random_state=random_state
    )
    cluster_ids = kmeans.fit_predict(target_embeddings).astype(np.int64)
    cluster_centroids = np.asarray(kmeans.cluster_centers_, dtype=np.float32)
    return cluster_ids, cluster_centroids


def _compute_class_centroids(
    seed_embeddings: np.ndarray,
    seed_labels: np.ndarray,
    num_classes: int,
) -> np.ndarray:
    """Compute one centroid per labeled seed class."""
    class_centroids = np.zeros(
        (num_classes, seed_embeddings.shape[1]),
        dtype=np.float32,
    )
    for class_id in range(num_classes):
        class_mask = seed_labels == class_id
        if not np.any(class_mask):
            raise ValueError(f"Missing seed samples for class {class_id}")
        class_centroids[class_id] = seed_embeddings[class_mask].mean(axis=0)
    return class_centroids


def _build_cluster_to_class_map(
    cluster_centroids: np.ndarray,
    class_centroids: np.ndarray,
) -> dict[int, int]:
    """Match KMeans clusters to semantic classes with Hungarian assignment."""
    centroid_distances = np.linalg.norm(
        cluster_centroids[:, None, :] - class_centroids[None, :, :],
        axis=2,
    )
    cluster_indices, class_indices = linear_sum_assignment(centroid_distances)
    return {
        int(cluster_index): int(class_index)
        for cluster_index, class_index in zip(cluster_indices, class_indices)
    }


def _assign_class_labels(
    cluster_ids: np.ndarray,
    cluster_to_class: dict[int, int],
) -> np.ndarray:
    """Map each cluster id to its matched semantic class."""
    return np.array(
        [cluster_to_class[int(cluster_id)] for cluster_id in cluster_ids],
        dtype=np.int64,
    )


def _compute_confidences(
    target_embeddings: np.ndarray,
    class_centroids: np.ndarray,
    hard_labels: np.ndarray,
) -> np.ndarray:
    """Estimate confidence from distances to semantic class centroids."""
    class_distances = np.linalg.norm(
        target_embeddings[:, None, :] - class_centroids[None, :, :],
        axis=2,
    )
    class_probabilities = softmax(-class_distances, axis=1)
    return class_probabilities[np.arange(target_embeddings.shape[0]), hard_labels]
