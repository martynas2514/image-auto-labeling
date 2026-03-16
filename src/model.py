"""Define the default image model used by the bootstrap pipeline."""

from __future__ import annotations

import torch
from torch import nn


class SmallCNNEmbedder(nn.Module):
    """Small CNN that returns both embeddings and class logits.

    The network is intentionally lightweight so it can serve as a default
    baseline across small image-classification tasks without assuming a fixed
    input resolution.
    """

    def __init__(
        self,
        *,
        sample_shape: tuple[int, ...],
        embedding_dim: int = 64,
        num_classes: int = 10,
    ) -> None:
        """Initialize the default image embedder/classifier.

        Args:
            sample_shape:
                Input image shape as ``(channels, height, width)``.
            embedding_dim:
                Size of the embedding vector returned before classification.
            num_classes:
                Number of output classes predicted by the classifier head.

        Raises:
            ValueError:
                If ``sample_shape`` is not a 3D image tensor shape.
        """
        super().__init__()
        if len(sample_shape) != 3:
            raise ValueError(
                "sample_shape must be a 3-tuple of (channels, height, width)"
            )

        input_channels, _, _ = sample_shape
        self.feature_extractor = nn.Sequential(
            nn.Conv2d(input_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, embedding_dim),
        )
        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return embeddings and logits for a batch of input images.

        Args:
            inputs:
                Input tensor shaped ``[batch, channels, height, width]``.

        Returns:
            A pair ``(embeddings, logits)`` for the batch.
        """
        features = self.feature_extractor(inputs)
        embeddings = self.embedding_head(features)
        logits = self.classifier(embeddings)
        return embeddings, logits


def create_model(
    *,
    num_classes: int,
    sample_shape: tuple[int, ...],
    embedding_dim: int = 64,
) -> SmallCNNEmbedder:
    """Create the default image embedder/classifier model.

    Args:
        num_classes:
            Number of output classes.
        sample_shape:
            Input image shape as ``(channels, height, width)``.
        embedding_dim:
            Size of the intermediate embedding representation.

        Returns:
            The configured default CNN model.
    """
    return SmallCNNEmbedder(
        sample_shape=sample_shape,
        embedding_dim=embedding_dim,
        num_classes=num_classes,
    )
