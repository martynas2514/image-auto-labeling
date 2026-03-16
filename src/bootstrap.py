"""Run iterative pseudo-label fine-tuning and correction."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import logging
from typing import TypeAlias

import numpy as np
import torch
from scipy.special import softmax
from torch import nn

from src.label_correction import correct_pseudo_labels
from src.data import PseudoLabelDataModule
from src.train_embedder import extract_embeddings, train_model

DEFAULT_PSEUDO_MASK_THRESHOLD = 0.9
DEFAULT_CORRECTION_HIGH_CONFIDENCE_THRESHOLD = 0.9
DEFAULT_MAX_ITERATIONS = 10
DEFAULT_FINETUNE_MAX_EPOCHS = 4
DEFAULT_FINETUNE_EARLY_STOP_PATIENCE = 1
DEFAULT_FINETUNE_EARLY_STOP_MIN_DELTA = 1e-3
DEFAULT_FINETUNE_LEARNING_RATE = 5e-4
DEFAULT_FINETUNE_OPTIMIZER_NAME = "SGD"

LOGGER = logging.getLogger(__name__)

MetricValue: TypeAlias = float | int
IterationStats: TypeAlias = dict[str, MetricValue]


@dataclass(frozen=True)
class IterativeBootstrapResult:
    """Store the final outputs and diagnostics from iterative bootstrap.

    Attributes:
        final_model: Model after the last fine-tuning iteration.
        final_labels: Final corrected pseudo-labels.
        final_confidences: Final confidence values aligned with
            ``final_labels``.
        last_changed_mask: Mask of labels changed in the last iteration.
        changed_from_initial_mask: Mask of labels that differ from the initial
            pseudo-labels supplied to the loop.
        iteration_history: Per-iteration summary statistics.
        label_history: Label trajectory with shape
            ``(num_iterations + 1, num_samples)``.
        stability_summary: Aggregate stability metrics derived from
            ``label_history``.
    """

    final_model: nn.Module
    final_labels: np.ndarray
    final_confidences: np.ndarray
    last_changed_mask: np.ndarray
    changed_from_initial_mask: np.ndarray
    iteration_history: list[IterationStats]
    label_history: np.ndarray
    stability_summary: IterationStats



def run_iterative_bootstrap(
    dm: PseudoLabelDataModule,
    seed_model: nn.Module,
    device: torch.device,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    pseudo_mask_threshold: float = DEFAULT_PSEUDO_MASK_THRESHOLD,
    correction_high_confidence_threshold: float = DEFAULT_CORRECTION_HIGH_CONFIDENCE_THRESHOLD,
    knn_k: int = 10,
    knn_min_vote_ratio: float = 0.7,
    use_knn_agreement: bool = True,
    finetune_max_epochs: int = DEFAULT_FINETUNE_MAX_EPOCHS,
    finetune_early_stop_patience: int = DEFAULT_FINETUNE_EARLY_STOP_PATIENCE,
    finetune_early_stop_min_delta: float = DEFAULT_FINETUNE_EARLY_STOP_MIN_DELTA,
    finetune_learning_rate: float = DEFAULT_FINETUNE_LEARNING_RATE,
    finetune_optimizer_name: str = DEFAULT_FINETUNE_OPTIMIZER_NAME,
    logger: logging.Logger | None = None,
    log_progress: bool = True,
) -> IterativeBootstrapResult:
    """Run iterative fine-tuning and pseudo-label revision until labels stabilize.

    Args:
        dm: Data module with seed data and an initialized pseudo-labeled target
            dataset.
        seed_model: Initial model to copy and fine-tune during bootstrap.
        device: Torch device used for training and inference.
        max_iterations: Maximum number of bootstrap iterations to run.
        pseudo_mask_threshold: Minimum confidence required for a pseudo-labeled
            sample to participate in the next fine-tuning round.
        correction_high_confidence_threshold: Minimum classifier confidence used
            when deciding whether to relabel a sample.
        knn_k: Number of seed neighbors used by the correction kNN classifier.
        knn_min_vote_ratio: Minimum kNN vote ratio required to trust a relabel.
        use_knn_agreement: Whether to require kNN confirmation before applying
            classifier-proposed relabels.
        finetune_max_epochs: Maximum epochs per fine-tuning round.
        finetune_early_stop_patience: Early-stopping patience per round.
        finetune_early_stop_min_delta: Minimum validation-loss improvement
            required to reset fine-tuning patience.
        finetune_learning_rate: Fine-tuning learning rate.
        finetune_optimizer_name: Optimizer name passed through to
            :func:`src.train_embedder.train_model`.
        logger: Optional logger override.
        log_progress: Whether to emit progress logs.

    Returns:
        Final labels, model outputs, and stability diagnostics collected across
        all iterations.
    """
    # Validate the initial pseudo-labeled dataset and loop hyperparameters
    # before any fine-tuning work starts.
    _validate_bootstrap_inputs(
        dm=dm,
        max_iterations=max_iterations,
        pseudo_mask_threshold=pseudo_mask_threshold,
        correction_high_confidence_threshold=correction_high_confidence_threshold,
        knn_k=knn_k,
        knn_min_vote_ratio=knn_min_vote_ratio,
        finetune_max_epochs=finetune_max_epochs,
        finetune_early_stop_patience=finetune_early_stop_patience,
        finetune_early_stop_min_delta=finetune_early_stop_min_delta,
        finetune_learning_rate=finetune_learning_rate,
    )

    active_logger = logger or LOGGER
    initial_state = _initialize_bootstrap_state(dm=dm, seed_model=seed_model)
    current_state = initial_state

    # Track both per-iteration summaries and the full label trajectory so the
    # final output can report stability, not only final labels.
    label_history = [current_state.labels.copy()]
    iteration_history: list[IterationStats] = []
    last_iteration_result: _BootstrapIterationResult | None = None

    if log_progress:
        _log_bootstrap_start(
            logger=active_logger,
            max_iterations=max_iterations,
            pseudo_mask_threshold=pseudo_mask_threshold,
            correction_high_confidence_threshold=correction_high_confidence_threshold,
        )

    for iteration in range(max_iterations):
        # Only re-train on pseudo-labels that remain both confident and
        # classifier/kNN-consistent from the previous round.
        trainable_pseudo_mask = _trainable_pseudo_mask(
            state=current_state,
            pseudo_mask_threshold=pseudo_mask_threshold,
        )
        iteration_result = _run_bootstrap_iteration(
            data_module=dm,
            state=current_state,
            device=device,
            trainable_pseudo_mask=trainable_pseudo_mask,
            correction_high_confidence_threshold=correction_high_confidence_threshold,
            knn_k=knn_k,
            knn_min_vote_ratio=knn_min_vote_ratio,
            use_knn_agreement=use_knn_agreement,
            finetune_max_epochs=finetune_max_epochs,
            finetune_early_stop_patience=finetune_early_stop_patience,
            finetune_early_stop_min_delta=finetune_early_stop_min_delta,
            finetune_learning_rate=finetune_learning_rate,
            finetune_optimizer_name=finetune_optimizer_name,
            iteration=iteration,
        )

        current_state = iteration_result.state
        last_iteration_result = iteration_result
        label_history.append(current_state.labels.copy())
        iteration_history.append(iteration_result.stats)

        if log_progress:
            _log_iteration_summary(active_logger, iteration_result.stats)

        if int(iteration_result.stats["changed_labels"]) == 0:
            if log_progress:
                active_logger.info("Bootstrap converged after iteration %d", iteration)
            break

    if last_iteration_result is None:
        raise RuntimeError("Iterative fine-tuning did not produce outputs.")

    # Summarize how much the label set changed across the entire bootstrap run.
    label_history_array = np.stack(label_history, axis=0)
    stability_summary = _summarize_label_stability(label_history_array)
    changed_from_initial_mask = current_state.labels != initial_state.labels

    if log_progress:
        _log_stability_summary(active_logger, stability_summary)

    return IterativeBootstrapResult(
        final_model=current_state.model,
        final_labels=current_state.labels,
        final_confidences=current_state.confidences,
        last_changed_mask=last_iteration_result.changed_mask,
        changed_from_initial_mask=changed_from_initial_mask,
        iteration_history=iteration_history,
        label_history=label_history_array,
        stability_summary=stability_summary,
    )

# Build pseudo mask 

def _trainable_pseudo_mask(
    *,
    state: _BootstrapState,
    pseudo_mask_threshold: float,
) -> np.ndarray:
    """Return the mask of pseudo-labeled samples eligible for fine-tuning."""
    return (state.confidences >= pseudo_mask_threshold) & state.agreement_mask


# Input validation and initialization 

def _validate_bootstrap_inputs(
    dm: PseudoLabelDataModule,
    max_iterations: int,
    pseudo_mask_threshold: float,
    correction_high_confidence_threshold: float,
    knn_k: int,
    knn_min_vote_ratio: float,
    finetune_max_epochs: int,
    finetune_early_stop_patience: int,
    finetune_early_stop_min_delta: float,
    finetune_learning_rate: float,
) -> None:
    """Validate iterative bootstrap inputs and pseudo-label confidence arrays."""
    if dm.pseudo_dataset is None:
        raise ValueError(
            "Call dm.set_pseudo_labels(...) before run_iterative_bootstrap."
        )
    if dm.pseudo_dataset.labels is None:
        raise ValueError(
            "dm pseudo labels must be set before run_iterative_bootstrap."
        )

    labels = np.asarray(dm.pseudo_dataset.labels)
    confidences = np.asarray(dm.pseudo_dataset.weights)

    if labels.ndim != 1:
        raise ValueError("dm pseudo labels must be a 1D array")
    if confidences.ndim != 1:
        raise ValueError("dm pseudo confidences must be a 1D array")
    if labels.shape[0] != confidences.shape[0]:
        raise ValueError("dm pseudo labels and confidences must have the same length")
    if labels.shape[0] == 0:
        raise ValueError("dm pseudo labels must not be empty")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if not 0.0 <= pseudo_mask_threshold <= 1.0:
        raise ValueError("pseudo_mask_threshold must be in [0, 1]")
    if not 0.0 <= correction_high_confidence_threshold <= 1.0:
        raise ValueError("correction_high_confidence_threshold must be in [0, 1]")
    if knn_k < 1:
        raise ValueError("knn_k must be >= 1")
    if not 0.0 <= knn_min_vote_ratio <= 1.0:
        raise ValueError("knn_min_vote_ratio must be in [0, 1]")
    if finetune_max_epochs < 1:
        raise ValueError("finetune_max_epochs must be >= 1")
    if finetune_early_stop_patience < 1:
        raise ValueError("finetune_early_stop_patience must be >= 1")
    if finetune_early_stop_min_delta < 0:
        raise ValueError("finetune_early_stop_min_delta must be >= 0")
    if finetune_learning_rate <= 0:
        raise ValueError("finetune_learning_rate must be > 0")


def _initialize_bootstrap_state(
    *,
    dm: PseudoLabelDataModule,
    seed_model: nn.Module,
) -> _BootstrapState:
    """Build the initial loop state from the data module and seed model."""
    if dm.pseudo_dataset is None:
        raise ValueError("dm.pseudo_dataset must be initialized before bootstrap.")
    if dm.pseudo_dataset.labels is None:
        raise ValueError("dm.pseudo_dataset.labels must be initialized before bootstrap.")

    initial_labels = np.asarray(
        dm.pseudo_dataset.labels,
        dtype=np.int64,
    ).reshape(-1).copy()
    initial_confidences = np.asarray(
        dm.pseudo_dataset.weights,
        dtype=np.float32,
    ).reshape(-1).copy()

    return _BootstrapState(
        model=deepcopy(seed_model),
        labels=initial_labels,
        confidences=initial_confidences,
        agreement_mask=np.ones_like(initial_labels, dtype=bool),
    )




def _run_bootstrap_iteration(
    data_module: PseudoLabelDataModule,
    state: _BootstrapState,
    device: torch.device,
    trainable_pseudo_mask: np.ndarray,
    correction_high_confidence_threshold: float,
    knn_k: int,
    knn_min_vote_ratio: float,
    use_knn_agreement: bool,
    finetune_max_epochs: int,
    finetune_early_stop_patience: int,
    finetune_early_stop_min_delta: float,
    finetune_learning_rate: float,
    finetune_optimizer_name: str,
    iteration: int,
) -> _BootstrapIterationResult:
    """Run one bootstrap iteration and return updated state plus diagnostics.

    Args:
        data_module: Data module that provides joint, validation, and inference
            loaders.
        state: Current bootstrap state.
        device: Torch device used for training and inference.
        trainable_pseudo_mask: Boolean mask selecting pseudo-labels to include
            in this fine-tuning round.
        correction_high_confidence_threshold: Confidence threshold passed to
            pseudo-label correction.
        knn_k: Number of seed neighbors used by the correction kNN classifier.
        knn_min_vote_ratio: Minimum kNN vote ratio required to trust a relabel.
        use_knn_agreement: Whether to require kNN confirmation before relabeling.
        finetune_max_epochs: Maximum epochs for this fine-tuning round.
        finetune_early_stop_patience: Early-stopping patience for this round.
        finetune_early_stop_min_delta: Minimum validation-loss improvement
            required to reset patience.
        finetune_learning_rate: Learning rate for this round.
        finetune_optimizer_name: Optimizer name for this round.
        iteration: Zero-based iteration index.

    Returns:
        Updated loop state plus per-iteration summary statistics.
    """
    # Convert the eligibility mask to a flat boolean array and keep track of
    # how much of the joint training set is active this round.
    trainable_pseudo_mask_array = np.asarray(
        trainable_pseudo_mask,
        dtype=bool,
    ).reshape(-1)
    trainable_pseudo_count = int(trainable_pseudo_mask_array.sum())
    trainable_count = len(data_module.seed_train_dataset) + trainable_pseudo_count
    total_train_count = len(data_module.seed_train_dataset) + len(state.labels)

    # Fine-tune on the seed data plus only the currently trusted pseudo-labels.
    updated_model = train_model(
        model=state.model,
        train_loader=data_module.joint_dataloader(
            pseudo_mask=trainable_pseudo_mask_array
        ),
        val_loader=data_module.val_dataloader(),
        device=device,
        max_epochs=finetune_max_epochs,
        early_stop_patience=finetune_early_stop_patience,
        early_stop_min_delta=finetune_early_stop_min_delta,
        learning_rate=finetune_learning_rate,
        optimizer_name=finetune_optimizer_name,
    )

    # Re-embed both seed and target sets with the updated model, then run the
    # conservative correction rule on the new target logits.
    seed_embeddings, _, seed_labels = extract_embeddings(
        updated_model,
        data_module.seed_embedding_dataloader(),
        device,
        return_targets=True,
    )
    target_embeddings, target_logits = extract_embeddings(
        updated_model,
        data_module.inference_dataloader(),
        device,
    )

    correction_result = correct_pseudo_labels(
        target_embeddings=target_embeddings,
        pseudo_labels=state.labels,
        seed_embeddings=seed_embeddings,
        seed_labels=seed_labels,
        classifier_logits=target_logits,
        high_confidence_threshold=correction_high_confidence_threshold,
        knn_k=knn_k,
        min_vote_ratio=knn_min_vote_ratio,
        use_knn_agreement=use_knn_agreement,
    )

    updated_labels = np.asarray(correction_result.corrected_labels, dtype=np.int64)
    updated_confidences = _confidences_for_labels_from_logits(
        logits=target_logits,
        labels=updated_labels,
    )
    changed_mask = updated_labels != state.labels

    # Carry the updated model, labels, confidences, and agreement mask into the
    # next iteration and refresh the data module's pseudo-label view.
    updated_state = _BootstrapState(
        model=updated_model,
        labels=updated_labels,
        confidences=updated_confidences,
        agreement_mask=np.asarray(
            correction_result.classifier_knn_agreement_mask,
            dtype=bool,
        ),
    )
    data_module.set_pseudo_labels(updated_state.labels, updated_state.confidences)

    return _BootstrapIterationResult(
        state=updated_state,
        changed_mask=changed_mask,
        stats=_build_iteration_stats(
            iteration=iteration,
            changed_mask=changed_mask,
            confidences=updated_confidences,
            trainable_count=trainable_count,
            total_train_count=total_train_count,
        ),
    )

# The rest of the file contains helper functions for summarizing and logging bootstrap iterations and stability metrics, as well as validating inputs and
# extracting confidence values from logits.

def _build_iteration_stats(
    *,
    iteration: int,
    changed_mask: np.ndarray,
    confidences: np.ndarray,
    trainable_count: int,
    total_train_count: int,
) -> IterationStats:
    """Assemble summary statistics for one bootstrap iteration."""
    changed_count = int(changed_mask.sum())
    return {
        "iteration": iteration,
        "changed_labels": changed_count,
        "changed_ratio": float(changed_mask.mean()),
        "avg_confidence": float(confidences.mean()),
        "trainable_count": trainable_count,
        "trainable_ratio": float(trainable_count / max(1, total_train_count)),
    }


def _log_bootstrap_start(
    *,
    logger: logging.Logger,
    max_iterations: int,
    pseudo_mask_threshold: float,
    correction_high_confidence_threshold: float,
) -> None:
    """Log the start of the iterative bootstrap loop."""
    logger.info(
        "Starting iterative bootstrap: max_iterations=%d, "
        "pseudo_mask_threshold=%.3f, "
        "correction_high_confidence_threshold=%.3f",
        max_iterations,
        pseudo_mask_threshold,
        correction_high_confidence_threshold,
    )


def _log_iteration_summary(logger: logging.Logger, stats: IterationStats) -> None:
    """Log summary statistics for one bootstrap iteration."""
    logger.info(
        "Bootstrap iteration %d: changed_labels=%d, changed_ratio=%.4f, "
        "avg_confidence=%.4f, trainable_count=%d, trainable_ratio=%.4f",
        stats["iteration"],
        stats["changed_labels"],
        stats["changed_ratio"],
        stats["avg_confidence"],
        stats["trainable_count"],
        stats["trainable_ratio"],
    )


def _log_stability_summary(
    logger: logging.Logger,
    stability_summary: IterationStats,
) -> None:
    """Log aggregate label-stability metrics after bootstrap completes."""
    logger.info(
        "Bootstrap stability: unstable_samples=%d, flipping_samples=%d, "
        "oscillating_samples=%d",
        stability_summary["unstable_samples"],
        stability_summary["flipping_samples"],
        stability_summary["oscillating_samples"],
    )


def _confidences_for_labels_from_logits(
    logits: np.ndarray,
    labels: np.ndarray,
) -> np.ndarray:
    """Return the classifier probabilities assigned to specific labels.

    Args:
        logits: Logit matrix with shape ``(n_samples, n_classes)``.
        labels: Label indices whose probabilities should be read from
            ``logits``.

    Returns:
        A one-dimensional array of probabilities aligned with ``labels``.
    """
    # Normalize the arrays first so shape validation and probability lookup
    # happen against consistent NumPy types.
    logits_array = np.asarray(logits, dtype=np.float32)
    labels_array = np.asarray(labels, dtype=np.int64).reshape(-1)

    if logits_array.ndim != 2:
        raise ValueError(
            "logits must be a 2D array of shape (n_samples, n_classes)"
        )
    if labels_array.ndim != 1:
        raise ValueError("labels must be a 1D array")
    if logits_array.shape[0] != labels_array.shape[0]:
        raise ValueError("logits and labels must contain the same number of samples")
    if logits_array.shape[1] == 0:
        raise ValueError("logits must contain at least one class")
    if np.any(labels_array < 0) or np.any(labels_array >= logits_array.shape[1]):
        raise ValueError("labels contain indices outside the valid class range")

    probabilities = softmax(logits_array, axis=1)
    return probabilities[np.arange(labels_array.shape[0]), labels_array]


def _summarize_label_stability(label_history: np.ndarray) -> IterationStats:
    """Summarize how labels changed across bootstrap iterations.

    Args:
        label_history: Array with shape ``(num_iterations + 1, num_samples)``.

    Returns:
        Aggregate metrics describing label volatility across the full history.
    """
    # Compare each iteration against the previous one, then summarize how many
    # samples changed once, changed repeatedly, or oscillated back to old labels.
    if label_history.ndim != 2:
        raise ValueError("label_history must be a 2D array")
    if label_history.shape[0] < 1:
        raise ValueError("label_history must contain at least one iteration")

    num_iterations = int(label_history.shape[0] - 1)
    if label_history.shape[0] == 1 or label_history.shape[1] == 0:
        return _empty_stability_summary(num_iterations)

    changes_per_sample = np.sum(label_history[1:] != label_history[:-1], axis=0)
    unstable_mask = changes_per_sample > 0
    flipping_mask = changes_per_sample > 1
    oscillating_mask = np.array(
        [
            _has_label_oscillation(label_history[:, sample_index])
            for sample_index in range(label_history.shape[1])
        ],
        dtype=bool,
    )

    return {
        "num_iterations": num_iterations,
        "unstable_samples": int(unstable_mask.sum()),
        "unstable_ratio": float(unstable_mask.mean()),
        "flipping_samples": int(flipping_mask.sum()),
        "flipping_ratio": float(flipping_mask.mean()),
        "oscillating_samples": int(oscillating_mask.sum()),
        "oscillating_ratio": float(oscillating_mask.mean()),
        "avg_changes_per_sample": float(changes_per_sample.mean()),
        "max_changes_for_one_sample": int(changes_per_sample.max()),
    }


def _empty_stability_summary(num_iterations: int) -> IterationStats:
    """Return the zero-valued stability summary for degenerate histories."""
    return {
        "num_iterations": num_iterations,
        "unstable_samples": 0,
        "unstable_ratio": 0.0,
        "flipping_samples": 0,
        "flipping_ratio": 0.0,
        "oscillating_samples": 0,
        "oscillating_ratio": 0.0,
        "avg_changes_per_sample": 0.0,
        "max_changes_for_one_sample": 0,
    }


def _has_label_oscillation(label_path: np.ndarray) -> bool:
    """Return whether a label sequence revisits an earlier label after changing."""
    if label_path.size == 0:
        return False

    seen_labels = {int(label_path[0])}
    previous_label = int(label_path[0])

    for raw_label in label_path[1:]:
        current_label = int(raw_label)
        if current_label != previous_label and current_label in seen_labels:
            return True
        seen_labels.add(current_label)
        previous_label = current_label

    return False

@dataclass(frozen=True)
class _BootstrapState:
    """Store the evolving state carried across bootstrap iterations."""

    model: nn.Module
    labels: np.ndarray
    confidences: np.ndarray
    agreement_mask: np.ndarray


@dataclass(frozen=True)
class _BootstrapIterationResult:
    """Store outputs produced by a single bootstrap iteration."""

    state: _BootstrapState
    changed_mask: np.ndarray
    stats: IterationStats
