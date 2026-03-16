# MNIST Bootstrapping

This repository contains a dockerized Python solution for automatic
pre-labelling of the **MNIST training split** using only the
**MNIST test split** as the labeled seed set.

The task solved here is:

1. Download MNIST.
2. Use the test split as the seed set.
3. Pretend the training split has no labels.
4. Train an initial classifier on the seed set only.
5. Generate embeddings for the training split.
6. Project embeddings to 2D, visualize them, and cluster them into `10`
   clusters.
7. Assign initial labels to training samples from the discovered clusters.
8. Re-train using only the created labels and automatically correct label
   errors without using training ground truth.
9. Report accuracy before and after correction, using target ground truth only
   for final evaluation.

The main executable for the assignment is
[`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py).

## MNIST example results

The repository already contains example outputs from a full MNIST run under
`outputs/examples/mnist_example/`.

Embedding examples from [`docs/images/`](docs/images):

| Initial pseudo-labels | Final corrected labels | Ground truth |
| --- | --- | --- |
| ![Initial pseudo-label embeddings](docs/images/initial_target_labels_umap.png) | ![Final corrected-label embeddings](docs/images/final_target_labels_umap.png) | ![Ground-truth embeddings](docs/images/target_ground_truth_labels_umap.png) |

Accuracy summary from the example evaluation artifacts:

| Metric | Value |
| --- | --- |
| Initial pseudo-label accuracy | `0.980067` |
| Final corrected-label accuracy | `0.980350` |
| Absolute improvement | `0.000283` |

Bootstrap summary from the example diagnostics:

| Metric | Value |
| --- | --- |
| Target samples | `60000` |
| Final labels changed from initial labels | `160` |
| Changed ratio | `0.002667` |
| Auto-labeled at threshold `0.7` | `58732` |
| Flagged for manual review | `1268` |

Label changes by bootstrap iteration:

| Iteration | Labels changed | Changed ratio | Avg confidence | Trainable ratio |
| --- | --- | --- | --- | --- |
| `0` | `113` | `0.001883` | `0.973013` | `0.938721` |
| `1` | `11` | `0.000183` | `0.974878` | `0.962765` |
| `2` | `5` | `0.000083` | `0.976278` | `0.964676` |
| `3` | `6` | `0.000100` | `0.977383` | `0.966132` |
| `4` | `9` | `0.000150` | `0.978333` | `0.967382` |
| `5` | `2` | `0.000033` | `0.979099` | `0.968250` |
| `6` | `4` | `0.000067` | `0.979783` | `0.968853` |
| `7` | `3` | `0.000050` | `0.980351` | `0.969603` |
| `8` | `4` | `0.000067` | `0.980867` | `0.970309` |
| `9` | `3` | `0.000050` | `0.981359` | `0.971000` |

Target ground-truth labels are used only for this final evaluation stage, not
for pseudo-label generation or correction.

## Quick start

Build the image:

```bash
docker build -t mnist-bootstrapping .
```

Run the default pipeline:

```bash
docker run --rm -it \
  -v "$(pwd)/data:/workspace/data" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  mnist-bootstrapping
```

Run with explicit optional arguments:

```bash
docker run --rm -it \
  -v "$(pwd)/data:/workspace/data" \
  -v "$(pwd)/outputs:/workspace/outputs" \
  mnist-bootstrapping \
  uv run python run_mnist_bootstrapping.py \
    --download \
    --output-dir outputs/mnist_bootstrapping \
    --device cpu \
    --batch-size 256 \
    --max-epochs 40 \
    --early-stop-patience 4 \
    --cross-entropy-smoothing 0.1 \
    --learning-rate 0.001 \
    --bootstrap-iterations 10 \
    --pseudo-mask-threshold 0.8 \
    --correction-threshold 0.5 \
    --manual-review-threshold 0.7 \
    --bootstrap-epochs 4 \
    --bootstrap-patience 1 \
    --bootstrap-lr 0.0005
```

The mounted `data/` and `outputs/` directories on the host are reused by the
container, so downloaded MNIST files and generated results remain outside the
image.

## End-to-end execution flow

| Order | Stage | What happens | Main file(s) |
| --- | --- | --- | --- |
| 1 | Entry point | Parse CLI args, configure logging, download/load MNIST, use test as seed and train as target, build `PipelineConfig`, call the pipeline, then run final evaluation. | [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py) |
| 2 | Pipeline setup | Set random seed, create output directories, resolve device, load datasets, extract seed labels, resolve class count. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/utils.py`](src/utils.py) |
| 3 | Data module | Wrap datasets, split the seed set into train and validation, create seed, validation, embedding, inference, and joint bootstrap dataloaders. | [`src/data.py`](src/data.py) |
| 4 | Model creation | Build the CNN that returns both embeddings and logits. | [`src/model.py`](src/model.py) |
| 5 | Initial supervised training | Train the first classifier on the seed train split and validate on the seed validation split. | [`src/train_embedder.py`](src/train_embedder.py), [`src/run_pipeline.py`](src/run_pipeline.py) |
| 6 | Embedding extraction | Extract embeddings and logits for the full seed set and the full target set. | [`src/train_embedder.py`](src/train_embedder.py), [`src/run_pipeline.py`](src/run_pipeline.py) |
| 7 | Initial pseudo-labeling | Cluster target embeddings, compute seed centroids, match clusters to classes, assign initial labels and confidences, save the initial visualization. | [`src/pseudo_label.py`](src/pseudo_label.py), [`src/evaluation.py`](src/evaluation.py), [`src/run_pipeline.py`](src/run_pipeline.py) |
| 8 | Iterative refinement | Select confident pseudo-labels, retrain on seed plus pseudo-labels, detect disagreements, apply conservative corrections, repeat until stable or out of iterations. | [`src/bootstrap.py`](src/bootstrap.py), [`src/label_correction.py`](src/label_correction.py), [`src/data.py`](src/data.py), [`src/train_embedder.py`](src/train_embedder.py) |
| 9 | Persistence and evaluation | Save model checkpoint, labels, diagnostics, plots, classification reports, confusion matrices, and final before/after metrics. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/evaluation.py`](src/evaluation.py), [`src/utils.py`](src/utils.py), [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py) |

## Algorithm

| Step | Action | Responsible file(s) |
| --- | --- | --- |
| 1 | Load MNIST and parse run settings. | [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py) |
| 2 | Use the **MNIST test split** as the labeled seed set and the **MNIST training split** as the unlabeled target set. | [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py) |
| 3 | Build `PipelineConfig` and start the pipeline. | [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py), [`src/run_pipeline.py`](src/run_pipeline.py) |
| 4 | Create the data module and split the seed set into seed-train and seed-validation subsets. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/data.py`](src/data.py) |
| 5 | Create the CNN model that outputs both embeddings and logits. | [`src/model.py`](src/model.py), [`src/run_pipeline.py`](src/run_pipeline.py) |
| 6 | Train the initial classifier using only the labeled seed data. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/train_embedder.py`](src/train_embedder.py) |
| 7 | Extract embeddings for the full seed set and the full target set. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/train_embedder.py`](src/train_embedder.py) |
| 8 | Project the target embeddings to 2D and save the initial visualization. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/evaluation.py`](src/evaluation.py) |
| 9 | Cluster the target embeddings into `10` clusters with KMeans. | [`src/pseudo_label.py`](src/pseudo_label.py) |
| 10 | Compute one centroid per seed class from labeled seed embeddings. | [`src/pseudo_label.py`](src/pseudo_label.py) |
| 11 | Match target clusters to digit classes using Hungarian assignment. | [`src/pseudo_label.py`](src/pseudo_label.py) |
| 12 | Convert each target cluster id into an initial pseudo-label and compute an initial confidence score for each target sample. | [`src/pseudo_label.py`](src/pseudo_label.py) |
| 13 | Mark confident pseudo-labeled target samples as eligible for retraining. | [`src/bootstrap.py`](src/bootstrap.py), [`src/data.py`](src/data.py) |
| 14 | Re-train the model using labeled seed samples plus confident pseudo-labeled target samples. | [`src/bootstrap.py`](src/bootstrap.py), [`src/train_embedder.py`](src/train_embedder.py) |
| 15 | Recompute target embeddings and logits with the updated model. | [`src/bootstrap.py`](src/bootstrap.py), [`src/train_embedder.py`](src/train_embedder.py) |
| 16 | Detect likely pseudo-label errors without using target ground truth. A target sample is considered for relabeling only when the updated classifier predicts a class different from its current pseudo-label and the classifier’s confidence for that predicted class exceeds the correction threshold. For each such candidate, we apply a kNN classifier fitted on the seed embeddings. The relabel is approved only if kNN predicts the same class as the classifier and the proportion of neighbors voting for that class exceeds a predefined vote-ratio threshold.
 | [`src/label_correction.py`](src/label_correction.py), [`src/bootstrap.py`](src/bootstrap.py) |
| 17 | Apply the update rule as follows. If a sample passes all correction checks, its pseudo-label is replaced with the agreed class; otherwise, its current pseudo-label is retained. After each update, per-sample confidence scores are recomputed from the classifier outputs. In the next bootstrap training round, only pseudo-labeled samples whose confidence exceeds the pseudo-mask threshold and whose agreement flag is positive are used for fine-tuning. The procedure stops when no labels change in an iteration or when the maximum number of iterations is reached. | [`src/bootstrap.py`](src/bootstrap.py) |
| 18 | Save the model checkpoint, initial labels, final labels, diagnostics, and final 2D visualizations. | [`src/run_pipeline.py`](src/run_pipeline.py), [`src/utils.py`](src/utils.py), [`src/train_embedder.py`](src/train_embedder.py), [`src/evaluation.py`](src/evaluation.py) |
| 19 | Compare initial pseudo-labels and final corrected labels against target ground truth and save evaluation reports. | [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py), [`src/evaluation.py`](src/evaluation.py), [`src/train_embedder.py`](src/train_embedder.py) |

Ground-truth labels from the target set are used **only for the final
evaluation step**, not for pseudo-label generation or correction.

## Outputs

The pipeline writes:

- `models/bootstrap_model.pt`
- `labels/initial_pseudo_labels.npz`
- `labels/final_labels.npz`
- `labels/prelabeled_target_dataset.npz`
- `metrics/pipeline_diagnostics.json`
- embedding figures
- evaluation figures for the MNIST run

| Output | What it contains |
| --- | --- |
| `models/bootstrap_model.pt` | Final PyTorch checkpoint saved as a `state_dict`. |
| `labels/initial_pseudo_labels.npz` | Initial pseudo-labels, confidences, and cluster ids. |
| `labels/final_labels.npz` | Final labels, confidences, and `changed_mask`. |
| `labels/prelabeled_target_dataset.npz` | Reusable pseudo-labeled target dataset with images, labels, confidences, and review flags. |
| `metrics/pipeline_diagnostics.json` | JSON summary of config, device, class count, cluster-to-class mapping, checkpoint path, and bootstrap history. |
| figures | Initial/final embedding plots, target-ground-truth visualization, and confusion matrices. |

## Project structure

| Path | What it does |
| --- | --- |
| [`run_mnist_bootstrapping.py`](run_mnist_bootstrapping.py) | Main submission entry point for the MNIST task. |
| [`src/run_pipeline.py`](src/run_pipeline.py) | Main orchestration entry point that runs the bootstrapping stages. |
| [`src/data.py`](src/data.py) | Dataset wrappers, train/validation split logic, and dataloader creation. |
| [`src/model.py`](src/model.py) | CNN model that outputs embeddings and logits. |
| [`src/train_embedder.py`](src/train_embedder.py) | Supervised training, embedding extraction, and checkpoint saving. |
| [`src/pseudo_label.py`](src/pseudo_label.py) | KMeans clustering, centroid matching, initial pseudo-label assignment, and confidence estimation. |
| [`src/label_correction.py`](src/label_correction.py) | Conservative automatic pseudo-label correction with classifier and kNN agreement. |
| [`src/bootstrap.py`](src/bootstrap.py) | Iterative retraining and refinement loop. |
| [`src/evaluation.py`](src/evaluation.py) | 2D visualizations, confusion matrices, and evaluation metrics. |
| [`src/utils.py`](src/utils.py) | Seeding, JSON writing, and output directory helpers. |
| [`examples/mnist_example.py`](examples/mnist_example.py) | Secondary MNIST example runner retained as a simpler demo. |
| [`.agents/skills/python-pep-enforcer/SKILL.md`](.agents/skills/python-pep-enforcer/SKILL.md) | In-repo skill instructions for coding-agent use. |

## Generic pipeline

Although the repository is centered on the MNIST assignment, the core pipeline
in [`src/run_pipeline.py`](src/run_pipeline.py) can also run on more general
file-backed or in-memory datasets.

Supported input styles:

- in-memory PyTorch-style datasets
- file-backed datasets in `.npz`, `.pt`, or `.pth` format

Expected file-backed format:

- `images`: shape `[N, C, H, W]`
- `labels`: shape `[N]`

Run the generic pipeline from the CLI:

```bash
uv run python -m src.run_pipeline \
  --seed-dataset-path path/to/seed_dataset.npz \
  --target-dataset-path path/to/target_dataset.npz
```

Or call it directly from Python:

```python
from pathlib import Path

import torch
from torch.utils.data import TensorDataset

from src.run_pipeline import PipelineConfig, run_pipeline

seed_images = torch.randn(1000, 1, 28, 28)
seed_labels = torch.randint(0, 10, (1000,))
target_images = torch.randn(5000, 1, 28, 28)
target_placeholder_labels = torch.full((5000,), -1, dtype=torch.long)

seed_dataset = TensorDataset(seed_images, seed_labels)
target_dataset = TensorDataset(target_images, target_placeholder_labels)

config = PipelineConfig(
    seed_dataset=seed_dataset,
    target_dataset=target_dataset,
    output_dir=Path("outputs/python_run"),
    batch_size=128,
    max_epochs=20,
    iterative_bootstrap=True,
)

result = run_pipeline(config)
print(result.final_labels.shape)
```

## Examples and notebooks

Additional MNIST materials:

- [`examples/mnist_example.py`](examples/mnist_example.py)
- [`notebooks/run_pipeline_demo.py`](notebooks/run_pipeline_demo.py)
- [`notebooks/mnist_bootstrap_presentation.py`](notebooks/mnist_bootstrap_presentation.py)
- [`notebooks/tunning.py`](notebooks/tunning.py)

Install notebook dependencies with:

```bash
uv sync --extra notebooks
```

Run the notebook demo:

```bash
uv run --extra notebooks marimo run notebooks/run_pipeline_demo.py
```
