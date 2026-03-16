# Image Bootstrapping Pipeline

This repository provides a generic image-classification bootstrapping pipeline.
In this project, "bootstrapping" means: train on a labeled seed set, generate
target pseudo-labels from embedding clusters, optionally refine those labels
with iterative retraining and conservative correction, and save a reusable
pseudo-labeled target dataset. The core pipeline is generic; MNIST and
CIFAR-10 are example wrappers around the same workflow.

## Quick Start

Run the generic pipeline on file-backed datasets:

```bash
uv run python -m src.run_pipeline \
  --seed-dataset-path path/to/seed_dataset.npz \
  --target-dataset-path path/to/target_dataset.npz \
  --output-dir outputs/generic_run \
  --batch-size 128 \
  --max-epochs 20 \
  --iterative-bootstrap
```

High-level flow:

1. Train an embedding classifier on the labeled seed dataset.
2. Extract embeddings for the seed and target datasets.
3. Cluster target embeddings and map clusters to seed classes.
4. Save initial pseudo-labels and embedding visualizations.
5. Optionally fine-tune on confident pseudo-labels and correct likely mistakes.
6. Save final labels, diagnostics, and evaluation artifacts.

## Input Format

The generic CLI accepts either in-memory datasets from Python or file-backed
datasets in `.npz`, `.pt`, or `.pth` format.

Expected file-backed fields:

- `images`: shape `[N, C, H, W]`
- `labels`: shape `[N]` for labeled datasets

Rules:

- seed datasets must include labels
- target labels are optional
- if target labels exist, the pipeline writes confusion matrices,
  classification reports, and summary metrics
- if target labels are absent, GT-only evaluation artifacts are skipped

## Examples

MNIST full example:

```bash
uv run python -m examples.mnist_example --download
```

MNIST small-seed example:

```bash
uv run python -m examples.mnist_small_seed_example \
  --seed-sample-count 50 \
  --download
```

CIFAR-10 example with the default Wide ResNet-28-2 model:

```bash
uv run python -m examples.cifar10_example --download
```

CIFAR-10 example with a smaller class-balanced seed set:

```bash
uv run python -m examples.cifar10_example \
  --seed-sample-count 250 \
  --download
```

The CIFAR-10 example defaults to this model factory:

```text
examples.cifar_models:create_wide_resnet_28_2
```

## CLI Parameters

Authoritative help is also available from:

```bash
uv run python -m src.run_pipeline --help
uv run python -m examples.mnist_example --help
uv run python -m examples.mnist_small_seed_example --help
uv run python -m examples.cifar10_example --help
```

### Generic Pipeline: `python -m src.run_pipeline`

Dataset and paths:

- `--data-dir`: base data directory, default `./data`
- `--output-dir`: output directory, default `./outputs`
- `--seed-dataset-path`: labeled seed dataset file, required for CLI usage
- `--target-dataset-path`: target dataset file, required for CLI usage

Training:

- `--batch-size`: batch size, default `256`
- `--max-epochs`: seed-model training epochs, default `50`
- `--early-stop-patience`: early-stop patience, default `5`
- `--early-stop-min-delta`: minimum validation improvement, default `1e-3`
- `--cross-entropy-smoothing`: label smoothing, default `0.0`
- `--learning-rate`: seed-model learning rate, default `1e-3`
- `--optimizer-name`: optimizer for seed training, default `adam`
- `--val-ratio`: seed validation split ratio, default `0.2`
- `--num-workers`: dataloader workers, default `0`
- `--device`: explicit device such as `cpu`, `cuda`, or `mps`; auto-selects if omitted
- `--seed`: random seed, default `42`

Model:

- `--num-classes`: optional explicit class count; otherwise inferred from seed labels
- `--model-factory-path`: optional `module:create_model` path for a custom model

Bootstrap and correction:

- `--iterative-bootstrap`: enable bootstrap refinement; disabled unless passed
- `--bootstrap-iterations`: maximum bootstrap rounds, default `10`
- `--pseudo-mask-threshold`: minimum confidence for pseudo-labeled training samples, default `0.9`
- `--correction-threshold`: minimum classifier confidence before relabeling is considered, default `0.9`
- `--knn-k`: number of neighbors for kNN agreement, default `10`
- `--knn-min-vote-ratio`: minimum vote ratio for kNN approval, default `0.7`
- `--use-knn-agreement` / `--no-use-knn-agreement`: require or disable kNN confirmation, default `--use-knn-agreement`
- `--manual-review-threshold`: confidence cutoff below which samples are flagged for review, default `0.98`
- `--bootstrap-epochs`: max epochs per bootstrap fine-tune round, default `4`
- `--bootstrap-patience`: early-stop patience inside bootstrap fine-tuning, default `1`
- `--bootstrap-min-delta`: minimum validation improvement inside bootstrap fine-tuning, default `1e-3`
- `--bootstrap-lr`: learning rate for bootstrap fine-tuning, default `5e-4`
- `--bootstrap-optimizer`: optimizer for bootstrap fine-tuning, default `SGD`

### Shared Example Parameters

The MNIST and CIFAR example runners share these flags:

- `--data-dir`: dataset directory, default `data`
- `--output-dir`: example output directory
- `--batch-size`: default `256`
- `--max-epochs`: default `40`
- `--early-stop-patience`: default `4`
- `--cross-entropy-smoothing`: default `0.1`
- `--learning-rate`: default `0.001`
- `--device`: explicit device or auto-select if omitted
- `--seed`: default `42`
- `--iterative-bootstrap` / `--no-iterative-bootstrap`: default enabled in examples
- `--bootstrap-iterations`: default `10`
- `--pseudo-mask-threshold`: default `0.8`
- `--correction-threshold`: default `0.5`
- `--knn-k`: default `10`
- `--knn-min-vote-ratio`: default `0.7`
- `--use-knn-agreement` / `--no-use-knn-agreement`: default `--use-knn-agreement`
- `--manual-review-threshold`: default `0.7`
- `--bootstrap-epochs`: default `4`
- `--bootstrap-patience`: default `1`
- `--bootstrap-lr`: default `0.0005`
- `--download` / `--no-download`: default `--download`

### MNIST Small-Seed Extra Parameter

`python -m examples.mnist_small_seed_example` adds:

- `--seed-sample-count`: total number of labeled seed samples to keep, default `50`

The subset is class-balanced.

### CIFAR-10 Extra Parameters

`python -m examples.cifar10_example` adds:

- `--seed-sample-count`: optional total number of labeled seed samples to keep; class-balanced when set
- `--model-factory-path`: model factory for the example, default `examples.cifar_models:create_wide_resnet_28_2`

## Custom Models

The generic pipeline accepts a custom model factory through:

```bash
--model-factory-path package.module:create_model
```

Factory contract:

```python
def create_model(*, num_classes: int, sample_shape: tuple[int, ...]) -> nn.Module:
    ...
```

The returned model must emit:

```python
embeddings, logits = model(images)
```

Where model selection happens:

- generic CLI: pass `--model-factory-path` to `python -m src.run_pipeline`
- CIFAR example: pass `--model-factory-path` to `python -m examples.cifar10_example`
- default CIFAR model: `examples.cifar_models:create_wide_resnet_28_2`
- concrete CIFAR model implementation: `examples/cifar_models.py`

Example override:

```bash
uv run python -m examples.cifar10_example \
  --model-factory-path your_package.your_module:create_model \
  --download
```

## Outputs

Every run writes:

- `models/bootstrap_model.pt`
- `labels/initial_pseudo_labels.npz`
- `labels/final_labels.npz`
- `labels/prelabeled_target_dataset.npz`
- `metrics/pipeline_diagnostics.json`
- `figures/initial_target_labels_umap.png`
- `figures/final_target_labels_umap.png`

When target labels are available, the pipeline also writes:

- `figures/target_ground_truth_labels_umap.png`
- `figures/confusion_initial_labels.png`
- `figures/confusion_final_labels.png`
- `metrics/classification_report_initial.txt`
- `metrics/classification_report_final.txt`
- `metrics/classification_report_final_auto_labeled.txt`
- `metrics/ground_truth_evaluation.json`

`classification_report_final_auto_labeled.txt` is computed only on samples with:

```text
confidence >= manual_review_threshold
```

## Repo Map

- `src/run_pipeline.py`: main generic CLI and orchestration
- `src/model.py`: default shape-aware baseline model
- `src/pseudo_label.py`: clustering and cluster-to-class mapping
- `src/bootstrap.py`: iterative retraining and correction loop
- `src/label_correction.py`: conservative correction logic
- `src/evaluation.py`: figures, reports, and metrics
- `examples/`: MNIST and CIFAR-10 example runners and model factories

## Docker

Build:

```bash
docker build -t image-bootstrapping .
```

The container defaults to the generic CLI help:

```bash
docker run --rm image-bootstrapping
```

Example invocation inside Docker:

```bash
docker run --rm -it \
  -v "$(pwd)/data:/workspace/data" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  image-bootstrapping \
  uv run python -m examples.cifar10_example --download
```
