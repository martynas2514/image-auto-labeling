import marimo

__generated_with = "0.20.4"
app = marimo.App(width="medium")


@app.cell
def _():
    from itertools import product
    from pathlib import Path
    import sys

    import marimo as mo
    import numpy as np
    import torch
    from torch.utils.data import ConcatDataset, DataLoader, Subset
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
    from src.evaluation import compute_metrics
    from src.model import create_model
    from src.pseudo_label import generate_pseudo_labels
    from src.train_embedder import extract_embeddings, train_model
    from src.utils import save_json, set_seed

    def choose_device() -> torch.device:
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps_backend = getattr(torch.backends, "mps", None)
        if mps_backend is not None and mps_backend.is_available():
            return torch.device("mps")
        return torch.device("cpu")

    def stratified_split_indices(
        labels: np.ndarray,
        train_per_class: int,
        val_per_class: int,
        pseudo_dev_per_class: int,
        seed: int,
    ) -> tuple[list[int], list[int], list[int]]:
        rng = np.random.default_rng(seed)
        train_indices: list[int] = []
        val_indices: list[int] = []
        pseudo_dev_indices: list[int] = []

        for class_id in np.unique(labels):
            class_indices = np.flatnonzero(labels == class_id)
            rng.shuffle(class_indices)
            required = train_per_class + val_per_class + pseudo_dev_per_class
            if class_indices.size < required:
                raise ValueError(
                    f"Class {int(class_id)} has only {class_indices.size} samples, "
                    f"but {required} are required"
                )

            train_stop = train_per_class
            val_stop = train_stop + val_per_class
            pseudo_dev_stop = val_stop + pseudo_dev_per_class
            train_indices.extend(class_indices[:train_stop].tolist())
            val_indices.extend(class_indices[train_stop:val_stop].tolist())
            pseudo_dev_indices.extend(class_indices[val_stop:pseudo_dev_stop].tolist())

        return train_indices, val_indices, pseudo_dev_indices

    def evaluate_manual_review_thresholds(
        predicted_labels: np.ndarray,
        true_labels: np.ndarray,
        confidences: np.ndarray,
        threshold_candidates: list[float],
    ) -> list[dict[str, float | int]]:
        """Summarize the auto-label/manual-review tradeoff per threshold."""
        predicted_labels_array = np.asarray(predicted_labels, dtype=np.int64).reshape(-1)
        true_labels_array = np.asarray(true_labels, dtype=np.int64).reshape(-1)
        confidences_array = np.asarray(confidences, dtype=np.float32).reshape(-1)

        if predicted_labels_array.shape != true_labels_array.shape:
            raise ValueError("predicted_labels and true_labels must share shape")
        if predicted_labels_array.shape != confidences_array.shape:
            raise ValueError("predicted_labels and confidences must share shape")

        results: list[dict[str, float | int]] = []
        total_count = max(1, predicted_labels_array.shape[0])

        for threshold in threshold_candidates:
            auto_mask = confidences_array >= float(threshold)
            auto_count = int(auto_mask.sum())
            manual_count = int((~auto_mask).sum())

            auto_accuracy = (
                float(
                    np.mean(predicted_labels_array[auto_mask] == true_labels_array[auto_mask])
                )
                if auto_count > 0
                else 0.0
            )
            manual_accuracy = (
                float(
                    np.mean(
                        predicted_labels_array[~auto_mask] == true_labels_array[~auto_mask]
                    )
                )
                if manual_count > 0
                else 0.0
            )

            results.append(
                {
                    "manual_review_threshold": float(threshold),
                    "auto_label_count": auto_count,
                    "auto_label_rate": float(auto_count / total_count),
                    "auto_label_accuracy": auto_accuracy,
                    "manual_count": manual_count,
                    "manual_rate": float(manual_count / total_count),
                    "manual_subset_accuracy": manual_accuracy,
                }
            )

        return results

    def select_manual_review_threshold(
        threshold_results: list[dict[str, float | int]],
        target_auto_label_accuracy: float,
    ) -> dict[str, float | int | str | bool]:
        """Pick the highest-coverage threshold that meets the accuracy target."""
        if not 0.0 <= target_auto_label_accuracy <= 1.0:
            raise ValueError("target_auto_label_accuracy must be in [0, 1]")
        if not threshold_results:
            raise ValueError("threshold_results must not be empty")

        eligible_results = [
            row
            for row in threshold_results
            if int(row["auto_label_count"]) > 0
            and float(row["auto_label_accuracy"]) >= target_auto_label_accuracy
        ]
        if eligible_results:
            chosen = max(
                eligible_results,
                key=lambda row: (
                    float(row["auto_label_rate"]),
                    float(row["auto_label_accuracy"]),
                ),
            )
            selection_reason = (
                "Highest auto-label coverage that still meets the target "
                "auto-label accuracy on pseudo_dev."
            )
            meets_target = True
        else:
            nonempty_results = [
                row for row in threshold_results if int(row["auto_label_count"]) > 0
            ]
            chosen = max(
                nonempty_results or threshold_results,
                key=lambda row: (
                    float(row["auto_label_accuracy"]),
                    float(row["auto_label_rate"]),
                ),
            )
            selection_reason = (
                "No candidate met the target auto-label accuracy on pseudo_dev, "
                "so this chooses the best available accuracy and coverage tradeoff."
            )
            meets_target = False

        return {
            **chosen,
            "target_auto_label_accuracy": float(target_auto_label_accuracy),
            "meets_target_accuracy": meets_target,
            "selection_reason": selection_reason,
        }

    return (
        ConcatDataset,
        DataLoader,
        PseudoLabelDataModule,
        Subset,
        choose_device,
        compute_metrics,
        create_model,
        datasets,
        evaluate_manual_review_thresholds,
        extract_embeddings,
        generate_pseudo_labels,
        mo,
        np,
        product,
        project_root,
        run_iterative_bootstrap,
        save_json,
        select_manual_review_threshold,
        set_seed,
        stratified_split_indices,
        train_model,
        transforms,
    )


@app.cell
def _(mo):
    mo.md("""
    # Hyperparameter Tuning Notebook

    This notebook follows a proxy-dev protocol instead of tuning directly on
    `MNIST train` labels.

    Protocol:

    1. split the labeled seed set (`MNIST test`) into:
       - `seed_train`
       - `seed_val`
       - `pseudo_dev`
    2. tune supervised training settings on `seed_val`
    3. pretend `pseudo_dev` is unlabeled
    4. run clustering and bootstrap on `pseudo_dev`
    5. evaluate only at the end against hidden `pseudo_dev` labels

    This keeps target-ground-truth tuning out of the final `MNIST train`
    evaluation.
    """)
    return


@app.cell
def _(mo):
    mo.md("""
    ## Search setup

    The defaults below are intentionally smaller than the full 10k seed set
    so the notebook stays usable. Increase them if you want a slower but
    more faithful search.

    The current bootstrap loop exposes:

    - `pseudo_mask_threshold`
    - `correction_threshold`

    This notebook also tunes a separate `manual_review_threshold` after
    bootstrap using proxy-dev labels. Samples above the threshold are
    considered safe to auto-label; samples below it are flagged for
    manual labeling.

    It does **not** currently expose `knn_k` or `min_vote_ratio`, so
    those stay at the module defaults inside `src.label_correction`.
    """)
    return


@app.cell
def _():
    train_per_class = 300
    val_per_class = 100
    pseudo_dev_per_class = 300
    batch_size = 256
    num_workers = 0

    smoothing_candidates = [0.0, 0.01, 0.05, 0.1]
    pseudo_mask_threshold_candidates = [0.5, 0.6, 0.7, 0.8, 0.9]
    correction_threshold_candidates = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    manual_review_threshold_candidates = [
        0.5,
        0.6,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        0.98,
        0.99,
    ]
    target_auto_label_accuracy = 0.98

    max_epochs = 20
    early_stop_patience = 3
    early_stop_min_delta = 1e-3
    learning_rate = 1e-3
    optimizer_name = "adam"

    bootstrap_iterations = 3
    bootstrap_epochs = 3
    bootstrap_patience = 1
    bootstrap_min_delta = 1e-3
    bootstrap_lr = 5e-4
    bootstrap_optimizer = "SGD"
    return (
        batch_size,
        bootstrap_epochs,
        bootstrap_iterations,
        bootstrap_lr,
        bootstrap_min_delta,
        bootstrap_optimizer,
        bootstrap_patience,
        correction_threshold_candidates,
        early_stop_min_delta,
        early_stop_patience,
        learning_rate,
        manual_review_threshold_candidates,
        max_epochs,
        num_workers,
        optimizer_name,
        pseudo_dev_per_class,
        pseudo_mask_threshold_candidates,
        smoothing_candidates,
        target_auto_label_accuracy,
        train_per_class,
        val_per_class,
    )


@app.cell
def _(
    batch_size,
    bootstrap_epochs,
    bootstrap_iterations,
    bootstrap_lr,
    bootstrap_min_delta,
    bootstrap_optimizer,
    bootstrap_patience,
    correction_threshold_candidates,
    early_stop_patience,
    learning_rate,
    manual_review_threshold_candidates,
    max_epochs,
    mo,
    pseudo_dev_per_class,
    pseudo_mask_threshold_candidates,
    smoothing_candidates,
    target_auto_label_accuracy,
    train_per_class,
    val_per_class,
):
    mo.vstack(
        [
            mo.md("## Active search grid"),
            {
                "train_per_class": train_per_class,
                "val_per_class": val_per_class,
                "pseudo_dev_per_class": pseudo_dev_per_class,
                "batch_size": batch_size,
                "smoothing_candidates": smoothing_candidates,
                "pseudo_mask_threshold_candidates": (
                    pseudo_mask_threshold_candidates
                ),
                "correction_threshold_candidates": correction_threshold_candidates,
                "manual_review_threshold_candidates": (
                    manual_review_threshold_candidates
                ),
                "target_auto_label_accuracy": target_auto_label_accuracy,
                "max_epochs": max_epochs,
                "early_stop_patience": early_stop_patience,
                "learning_rate": learning_rate,
                "bootstrap_iterations": bootstrap_iterations,
                "bootstrap_epochs": bootstrap_epochs,
                "bootstrap_patience": bootstrap_patience,
                "bootstrap_lr": bootstrap_lr,
                "bootstrap_optimizer": bootstrap_optimizer,
                "bootstrap_min_delta": bootstrap_min_delta,
            },
        ]
    )
    return


@app.cell
def _(
    Subset,
    datasets,
    np,
    project_root,
    pseudo_dev_per_class,
    stratified_split_indices,
    train_per_class,
    transforms,
    val_per_class,
):
    seed_dataset = datasets.MNIST(
        root=str(project_root / "data"),
        train=False,
        download=True,
        transform=transforms.ToTensor(),
    )
    seed_labels = np.asarray(seed_dataset.targets, dtype=np.int64)
    seed_train_indices, seed_val_indices, pseudo_dev_indices = stratified_split_indices(
        seed_labels,
        train_per_class=train_per_class,
        val_per_class=val_per_class,
        pseudo_dev_per_class=pseudo_dev_per_class,
        seed=42,
    )

    seed_train_dataset = Subset(seed_dataset, seed_train_indices)
    seed_val_dataset = Subset(seed_dataset, seed_val_indices)
    pseudo_dev_dataset = Subset(seed_dataset, pseudo_dev_indices)
    return (
        pseudo_dev_dataset,
        seed_dataset,
        seed_train_dataset,
        seed_val_dataset,
    )


@app.cell
def _(
    mo,
    pseudo_dev_dataset,
    seed_dataset,
    seed_train_dataset,
    seed_val_dataset,
):
    mo.vstack(
        [
            mo.md("## Split summary"),
            {
                "full_seed_samples": len(seed_dataset),
                "seed_train_samples": len(seed_train_dataset),
                "seed_val_samples": len(seed_val_dataset),
                "pseudo_dev_samples": len(pseudo_dev_dataset),
            },
        ]
    )
    return


@app.cell
def _(ConcatDataset, seed_train_dataset, seed_val_dataset):
    seed_reference_dataset = ConcatDataset([seed_train_dataset, seed_val_dataset])
    return (seed_reference_dataset,)


@app.cell
def _(
    DataLoader,
    batch_size,
    num_workers,
    seed_train_dataset,
    seed_val_dataset,
):
    seed_train_loader = DataLoader(
        seed_train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
    )
    seed_val_loader = DataLoader(
        seed_val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    return seed_train_loader, seed_val_loader


@app.cell
def _(mo):
    mo.md("""
    ## Stage 1: tune supervised training on `seed_val`

    This stage compares candidate label-smoothing values by:

    - training on `seed_train`
    - evaluating classifier accuracy on `seed_val`
    """)
    return


@app.cell
def _(choose_device, mo):
    device = choose_device()
    mo.md(f"Using device: `{device}`")
    return (device,)


@app.cell
def _(
    create_model,
    device,
    early_stop_min_delta,
    early_stop_patience,
    extract_embeddings,
    learning_rate,
    max_epochs,
    mo,
    np,
    optimizer_name,
    seed_train_loader,
    seed_val_loader,
    set_seed,
    smoothing_candidates,
    train_model,
):
    smoothing_results: list[dict[str, float | str]] = []
    best_model = None
    best_smoothing = None
    best_val_accuracy = float("-inf")

    for smoothing in smoothing_candidates:
        set_seed(42)
        model = create_model(num_classes=10, sample_shape=(1, 28, 28))
        model = train_model(
            model=model,
            train_loader=seed_train_loader,
            val_loader=seed_val_loader,
            device=device,
            max_epochs=max_epochs,
            early_stop_patience=early_stop_patience,
            early_stop_min_delta=early_stop_min_delta,
            cross_entropy_smoothing=smoothing,
            learning_rate=learning_rate,
            optimizer_name=optimizer_name,
        )
        _, val_logits, val_targets = extract_embeddings(
            model,
            seed_val_loader,
            device,
            return_targets=True,
        )
        val_predictions = val_logits.argmax(axis=1)
        val_accuracy = float(np.mean(val_predictions == val_targets))

        smoothing_results.append(
            {
                "smoothing": float(smoothing),
                "val_accuracy": val_accuracy,
            }
        )
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            best_smoothing = float(smoothing)
            best_model = model

    mo.vstack(
        [
            mo.md("### Smoothing search results"),
            smoothing_results,
            {
                "best_smoothing": best_smoothing,
                "best_val_accuracy": best_val_accuracy,
            },
        ]
    )
    return best_model, best_smoothing, smoothing_results


@app.cell
def _(mo):
    mo.md("""
    ## Stage 2: tune bootstrap thresholds on `pseudo_dev`

    In this stage, `pseudo_dev` is treated as if it were unlabeled. The
    notebook:

    1. extracts embeddings from the best supervised model
    2. creates initial pseudo-labels on `pseudo_dev`
    3. runs iterative bootstrap for each threshold combination
    4. evaluates only at the end against hidden `pseudo_dev` labels
    """)
    return


@app.cell
def _(
    DataLoader,
    batch_size,
    best_model,
    compute_metrics,
    device,
    extract_embeddings,
    generate_pseudo_labels,
    num_workers,
    pseudo_dev_dataset,
    seed_reference_dataset,
):
    seed_reference_loader = DataLoader(
        seed_reference_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )
    pseudo_dev_loader = DataLoader(
        pseudo_dev_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
    )

    seed_reference_embeddings, _, seed_reference_labels = extract_embeddings(
        best_model,
        seed_reference_loader,
        device,
        return_targets=True,
    )
    pseudo_dev_embeddings, _, pseudo_dev_true_labels = extract_embeddings(
        best_model,
        pseudo_dev_loader,
        device,
        return_targets=True,
    )

    initial_pseudo_result = generate_pseudo_labels(
        seed_embeddings=seed_reference_embeddings,
        target_embeddings=pseudo_dev_embeddings,
        seed_labels=seed_reference_labels,
        num_clusters=10,
        random_state=42,
    )
    initial_metrics = compute_metrics(
        pseudo_dev_true_labels,
        initial_pseudo_result.hard_labels,
    )
    return initial_metrics, initial_pseudo_result, pseudo_dev_true_labels


@app.cell
def _(initial_metrics, mo):
    mo.vstack(
        [
            mo.md("### Initial pseudo-label baseline on pseudo_dev"),
            initial_metrics,
        ]
    )
    return


@app.cell
def _(
    PseudoLabelDataModule,
    batch_size,
    best_model,
    bootstrap_epochs,
    bootstrap_iterations,
    bootstrap_lr,
    bootstrap_min_delta,
    bootstrap_optimizer,
    bootstrap_patience,
    compute_metrics,
    correction_threshold_candidates,
    device,
    initial_pseudo_result,
    mo,
    np,
    num_workers,
    product,
    pseudo_dev_dataset,
    pseudo_dev_true_labels,
    pseudo_mask_threshold_candidates,
    run_iterative_bootstrap,
    seed_reference_dataset,
    set_seed,
):
    threshold_results: list[dict[str, float | int]] = []
    best_threshold_result = None
    best_iterative_result = None
    best_final_accuracy = float("-inf")

    for pseudo_mask_threshold, correction_threshold in product(
        pseudo_mask_threshold_candidates,
        correction_threshold_candidates,
    ):
        set_seed(42)
        dm = PseudoLabelDataModule(
            seed_dataset=seed_reference_dataset,
            inference_dataset=pseudo_dev_dataset,
            val_ratio=0.2,
            batch_size=batch_size,
            seed=42,
            num_workers=num_workers,
        )
        dm.set_pseudo_labels(
            initial_pseudo_result.hard_labels,
            initial_pseudo_result.confidences,
        )

        iterative_result = run_iterative_bootstrap(
            dm=dm,
            seed_model=best_model,
            device=device,
            max_iterations=bootstrap_iterations,
            pseudo_mask_threshold=pseudo_mask_threshold,
            correction_high_confidence_threshold=correction_threshold,
            finetune_max_epochs=bootstrap_epochs,
            finetune_early_stop_patience=bootstrap_patience,
            finetune_early_stop_min_delta=bootstrap_min_delta,
            finetune_learning_rate=bootstrap_lr,
            finetune_optimizer_name=bootstrap_optimizer,
            log_progress=False,
        )

        final_metrics = compute_metrics(
            pseudo_dev_true_labels,
            iterative_result.final_labels,
        )
        result_row = {
            "pseudo_mask_threshold": float(pseudo_mask_threshold),
            "correction_threshold": float(correction_threshold),
            "initial_accuracy": float(
                np.mean(initial_pseudo_result.hard_labels == pseudo_dev_true_labels)
            ),
            "final_accuracy": float(final_metrics["accuracy"]),
            "final_macro_f1": float(final_metrics["macro_f1"]),
            "accuracy_gain": float(
                final_metrics["accuracy"]
                - np.mean(initial_pseudo_result.hard_labels == pseudo_dev_true_labels)
            ),
            "changed_labels": int(iterative_result.changed_from_initial_mask.sum()),
            "changed_ratio": float(iterative_result.changed_from_initial_mask.mean()),
            "avg_final_confidence": float(iterative_result.final_confidences.mean()),
        }
        threshold_results.append(result_row)

        if result_row["final_accuracy"] > best_final_accuracy:
            best_final_accuracy = float(result_row["final_accuracy"])
            best_threshold_result = result_row
            best_iterative_result = iterative_result

    threshold_results = sorted(
        threshold_results,
        key=lambda row: (row["final_accuracy"], row["final_macro_f1"]),
        reverse=True,
    )
    mo.vstack(
        [
            mo.md("### Threshold search results"),
            threshold_results,
            mo.md("### Best threshold configuration"),
            best_threshold_result,
        ]
    )
    return best_iterative_result, best_threshold_result, threshold_results


@app.cell
def _(mo):
    mo.md("""
    ## Stage 3: choose the auto-label vs manual-review threshold

    The rule used here is simple and explicit:

    - treat `pseudo_dev` labels as hidden ground truth
    - sweep confidence thresholds on the best bootstrap run
    - for each threshold, measure:
      - how many samples would be auto-labeled
      - how accurate those auto-labeled samples are
    - choose the threshold with the highest auto-label coverage that still
      meets the target auto-label accuracy

    In practice, this is the threshold you should use later on `MNIST train`
    to decide:

    - confidence >= threshold: auto-label
    - confidence < threshold: send for manual labeling
    """)
    return


@app.cell
def _(
    best_iterative_result,
    evaluate_manual_review_thresholds,
    manual_review_threshold_candidates,
    mo,
    pseudo_dev_true_labels,
    select_manual_review_threshold,
    target_auto_label_accuracy,
):
    review_threshold_results = evaluate_manual_review_thresholds(
        predicted_labels=best_iterative_result.final_labels,
        true_labels=pseudo_dev_true_labels,
        confidences=best_iterative_result.final_confidences,
        threshold_candidates=manual_review_threshold_candidates,
    )
    best_review_threshold_result = select_manual_review_threshold(
        threshold_results=review_threshold_results,
        target_auto_label_accuracy=target_auto_label_accuracy,
    )

    mo.vstack(
        [
            mo.md("### Manual review threshold search"),
            review_threshold_results,
            mo.md("### Selected manual review threshold"),
            best_review_threshold_result,
        ]
    )
    return best_review_threshold_result, review_threshold_results


@app.cell
def _(best_review_threshold_result, best_smoothing, best_threshold_result, mo):
    recommended_config = {
        "cross_entropy_smoothing": best_smoothing,
        "pseudo_mask_threshold": best_threshold_result["pseudo_mask_threshold"],
        "correction_threshold": best_threshold_result["correction_threshold"],
        "manual_review_threshold": best_review_threshold_result[
            "manual_review_threshold"
        ],
        "target_auto_label_accuracy": best_review_threshold_result[
            "target_auto_label_accuracy"
        ],
    }
    mo.vstack(
        [
            mo.md("## Recommended configuration from this notebook"),
            recommended_config,
        ]
    )
    return (recommended_config,)


@app.cell
def _(
    best_review_threshold_result,
    best_smoothing,
    best_threshold_result,
    project_root,
    recommended_config,
    review_threshold_results,
    save_json,
    smoothing_results: list[dict[str, float | str]],
    threshold_results: list[dict[str, float | int]],
):
    output_path = project_root / "outputs" / "metrics" / "tuning_results.json"
    save_json(
        {
            "best_smoothing": best_smoothing,
            "best_threshold_result": best_threshold_result,
            "best_review_threshold_result": best_review_threshold_result,
            "recommended_config": recommended_config,
            "smoothing_results": smoothing_results,
            "threshold_results": threshold_results,
            "review_threshold_results": review_threshold_results,
        },
        output_path,
    )
    return (output_path,)


@app.cell
def _(mo, output_path):
    mo.vstack(
        [
            mo.md("## Saved results"),
            {"tuning_results": str(output_path)},
        ]
    )
    return


if __name__ == "__main__":
    app.run()
