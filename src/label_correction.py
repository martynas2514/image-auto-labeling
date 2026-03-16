"""Correct pseudo-labels with classifier disagreement and seed-kNN agreement.

This module implements a deliberately simple correction rule:

1. Start from the initial pseudo-labels.
2. Compare them against the fine-tuned classifier predictions.
3. Keep only samples where the classifier disagrees and is confident.
4. Query a seed-labeled kNN classifier on those same samples.
5. Relabel only when the classifier and seed-kNN agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import softmax
from sklearn.neighbors import KNeighborsClassifier

DEFAULT_HIGH_CONFIDENCE_THRESHOLD = 0.95
DEFAULT_KNN_K = 10
DEFAULT_MIN_VOTE_RATIO = 0.7


@dataclass(frozen=True)
class CorrectionResult:
    """Store corrected labels and metadata about changed samples."""

    corrected_labels: np.ndarray
    changed_mask: np.ndarray
    classifier_knn_agreement_mask: np.ndarray


def correct_pseudo_labels(
    target_embeddings: np.ndarray,
    pseudo_labels: np.ndarray,
    seed_embeddings: np.ndarray,
    seed_labels: np.ndarray,
    classifier_logits: np.ndarray,
    high_confidence_threshold: float = DEFAULT_HIGH_CONFIDENCE_THRESHOLD,
    knn_k: int = DEFAULT_KNN_K,
    min_vote_ratio: float = DEFAULT_MIN_VOTE_RATIO,
    use_knn_agreement: bool = True,
) -> CorrectionResult:
    """Correct pseudo-labels with confident classifier disagreements.

    A sample is relabeled only when all of the following are true:

    1. The classifier prediction differs from the current pseudo-label.
    2. The classifier confidence is at least ``high_confidence_threshold``.
    3. When ``use_knn_agreement`` is enabled, a kNN classifier trained on seed
       embeddings predicts the same label.
    4. When ``use_knn_agreement`` is enabled, the kNN vote ratio is at least
       ``min_vote_ratio``.

    Args:
        target_embeddings: Embeddings for target samples to correct.
        pseudo_labels: Current pseudo-labels for the target samples.
        seed_embeddings: Embeddings for the labeled seed set.
        seed_labels: True labels for the seed embeddings.
        classifier_logits: Logits from the fine-tuned classifier on the target set.
        high_confidence_threshold: Minimum classifier confidence required before
            considering a relabel.
        knn_k: Number of seed neighbors used by the kNN classifier.
        min_vote_ratio: Minimum kNN class probability required to trust its vote.
        use_knn_agreement: Whether to require seed-kNN confirmation before
            applying a classifier-proposed relabel.

    Returns:
        Corrected labels, a per-sample change mask, and a classifier/kNN
        agreement mask.
    """
    # Validate and normalize inputs once so the correction rule can operate on
    # aligned NumPy arrays with consistent dtypes.
    _validate_correction_args(
        high_confidence_threshold=high_confidence_threshold,
        knn_k=knn_k,
        min_vote_ratio=min_vote_ratio,
    )
    normalized = _normalize_inputs(
        target_embeddings=target_embeddings,
        pseudo_labels=pseudo_labels,
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        classifier_logits=classifier_logits,
    )

    corrected_labels = normalized.pseudo_labels.copy()
    changed_mask = np.zeros_like(normalized.pseudo_labels, dtype=bool)

    # Use the fine-tuned classifier to propose relabel candidates, then use a
    # seed-trained kNN vote as the conservative confirmation signal.
    classifier_labels, classifier_confidences = _labels_and_confidences_from_logits(
        normalized.classifier_logits
    )

    # Only consider relabeling samples where the classifier confidently disagrees with the current pseudo-label.
    candidate_mask = _build_candidate_mask(
        pseudo_labels=normalized.pseudo_labels,
        classifier_labels=classifier_labels,
        classifier_confidences=classifier_confidences,
        high_confidence_threshold=high_confidence_threshold,
    )

    if use_knn_agreement:
        # Query the seed-trained kNN classifier for labels and vote ratios on the
        # same candidate samples.
        knn_labels, knn_vote_ratios = _knn_labels_and_vote_ratios(
            seed_embeddings=normalized.seed_embeddings,
            seed_labels=normalized.seed_labels,
            target_embeddings=normalized.target_embeddings,
            knn_k=knn_k,
        )

        # Only trust classifier corrections when the kNN prediction agrees and is
        # sufficiently confident.
        classifier_knn_agreement_mask = (knn_labels == classifier_labels) & (
            knn_vote_ratios >= min_vote_ratio
        )
    else:
        classifier_knn_agreement_mask = np.ones_like(
            normalized.pseudo_labels,
            dtype=bool,
        )

    # Only relabel samples that pass every safeguard at once: disagreement,
    # classifier confidence, and classifier/kNN agreement.
    for index in np.flatnonzero(candidate_mask):
        if not classifier_knn_agreement_mask[index]:
            continue
        corrected_labels[index] = classifier_labels[index]
        changed_mask[index] = True

    return CorrectionResult(
        corrected_labels=corrected_labels,
        changed_mask=changed_mask,
        classifier_knn_agreement_mask=classifier_knn_agreement_mask,
    )


def _validate_correction_args(
    *,
    high_confidence_threshold: float,
    knn_k: int,
    min_vote_ratio: float,
) -> None:
    """Validate user-facing pseudo-label correction hyperparameters."""
    if not 0 <= high_confidence_threshold <= 1:
        raise ValueError("high_confidence_threshold must be between 0 and 1")
    if knn_k < 1:
        raise ValueError("knn_k must be >= 1")
    if not 0 <= min_vote_ratio <= 1:
        raise ValueError("min_vote_ratio must be between 0 and 1")


def _normalize_inputs(
    target_embeddings: np.ndarray,
    pseudo_labels: np.ndarray,
    seed_embeddings: np.ndarray,
    seed_labels: np.ndarray,
    classifier_logits: np.ndarray,
) -> _NormalizedCorrectionInputs:
    """Convert inputs to consistent NumPy arrays and validate alignment."""
    # Normalize all correction inputs before checking that every array is
    # aligned sample-for-sample.

    target_embeddings_array = _as_2d_float_array("target_embeddings", target_embeddings)
    seed_embeddings_array = _as_2d_float_array("seed_embeddings", seed_embeddings)
    classifier_logits_array = _as_2d_float_array("classifier_logits", classifier_logits)
    pseudo_labels_array = np.asarray(pseudo_labels, dtype=np.int64).reshape(-1)
    seed_labels_array = np.asarray(seed_labels, dtype=np.int64).reshape(-1)

    if target_embeddings_array.shape[0] != pseudo_labels_array.shape[0]:
        raise ValueError("pseudo_labels length must match target_embeddings rows")
    if seed_embeddings_array.shape[0] != seed_labels_array.shape[0]:
        raise ValueError("seed_labels length must match seed_embeddings rows")
    if target_embeddings_array.shape[1] != seed_embeddings_array.shape[1]:
        raise ValueError("target_embeddings and seed_embeddings must share feature dim")
    if classifier_logits_array.shape[0] != target_embeddings_array.shape[0]:
        raise ValueError("classifier_logits rows must match target_embeddings rows")

    return _NormalizedCorrectionInputs(
        target_embeddings=target_embeddings_array,
        pseudo_labels=pseudo_labels_array,
        seed_embeddings=seed_embeddings_array,
        seed_labels=seed_labels_array,
        classifier_logits=classifier_logits_array,
    )


def _labels_and_confidences_from_logits(
    classifier_logits: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert classifier logits to hard labels and confidences."""

    classifier_probs = softmax(classifier_logits, axis=1)
    classifier_labels = classifier_probs.argmax(axis=1).astype(np.int64)
    classifier_confidences = classifier_probs.max(axis=1)
    return classifier_labels, classifier_confidences


def _build_candidate_mask(
    pseudo_labels: np.ndarray,
    classifier_labels: np.ndarray,
    classifier_confidences: np.ndarray,
    high_confidence_threshold: float,
) -> np.ndarray:
    """Select samples where a confident classifier disagrees."""

    disagreement_mask = classifier_labels != pseudo_labels
    confident_classifier_mask = classifier_confidences >= high_confidence_threshold
    return disagreement_mask & confident_classifier_mask


def _knn_labels_and_vote_ratios(
    seed_embeddings: np.ndarray,
    seed_labels: np.ndarray,
    target_embeddings: np.ndarray,
    knn_k: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Return kNN labels and vote ratios from a seed-trained classifier."""
    # Clamp the neighbor count to the available seed size so the same helper
    # works for small smoke tests and the full MNIST seed split.

    num_neighbors = min(max(1, knn_k), seed_embeddings.shape[0])
    knn = KNeighborsClassifier(n_neighbors=num_neighbors, weights="uniform")
    knn.fit(seed_embeddings, seed_labels)
    knn_labels = knn.predict(target_embeddings).astype(np.int64)
    knn_probabilities = knn.predict_proba(target_embeddings)
    if isinstance(knn_probabilities, list):
        raise TypeError("Expected single-output probability matrix from kNN")

    knn_vote_ratios = np.asarray(knn_probabilities, dtype=np.float32).max(axis=1)
    return knn_labels, knn_vote_ratios


def _as_2d_float_array(name: str, values: np.ndarray) -> np.ndarray:
    """Convert an array-like input to a 2D ``float32`` array."""
    array = np.asarray(values, dtype=np.float32)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return array


@dataclass(frozen=True)
class _NormalizedCorrectionInputs:
    """Store normalized correction inputs with explicit field names."""

    target_embeddings: np.ndarray
    pseudo_labels: np.ndarray
    seed_embeddings: np.ndarray
    seed_labels: np.ndarray
    classifier_logits: np.ndarray
