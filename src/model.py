from __future__ import annotations

import torch
from torch import nn


class SmallCNNEmbedder(nn.Module):
    """Small CNN that outputs embeddings and logits for MNIST."""

    def __init__(self, embedding_dim: int = 64, num_classes: int = 10) -> None:
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )

        self.embedding_head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(32 * 7 * 7, 128),
            nn.ReLU(inplace=True),
            nn.Linear(128, embedding_dim),
        )

        self.classifier = nn.Linear(embedding_dim, num_classes)

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:

        features = self.feature_extractor(inputs)
        embeddings = self.embedding_head(features)
        logits = self.classifier(embeddings)
        return embeddings, logits


def create_model(embedding_dim: int = 64, num_classes: int = 10) -> SmallCNNEmbedder:
    """Create the default embedder/classifier model."""
    return SmallCNNEmbedder(embedding_dim=embedding_dim, num_classes=num_classes)
