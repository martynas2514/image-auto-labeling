"""Model factories used by the CIFAR example runners."""

from __future__ import annotations

import torch
from torch import nn


class WideBasicBlock(nn.Module):
    """Wide ResNet residual block with optional projection shortcut."""

    def __init__(
        self,
        *,
        in_channels: int,
        out_channels: int,
        stride: int,
        dropout_rate: float,
    ) -> None:
        """Initialize the residual block."""
        super().__init__()
        self.norm1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.norm2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.shortcut: nn.Module
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=stride,
                bias=False,
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Return the residual block output."""
        residual = self.shortcut(inputs)
        outputs = self.relu1(self.norm1(inputs))
        outputs = self.conv1(outputs)
        outputs = self.relu2(self.norm2(outputs))
        outputs = self.dropout(outputs)
        outputs = self.conv2(outputs)
        return outputs + residual


class WideResNetEmbedder(nn.Module):
    """Wide ResNet that returns pooled embeddings and classification logits."""

    def __init__(
        self,
        *,
        sample_shape: tuple[int, ...],
        depth: int,
        widen_factor: int,
        num_classes: int,
        dropout_rate: float = 0.0,
    ) -> None:
        """Initialize the Wide ResNet backbone."""
        super().__init__()
        if len(sample_shape) != 3:
            raise ValueError(
                "sample_shape must be a 3-tuple of (channels, height, width)"
            )
        if (depth - 4) % 6 != 0:
            raise ValueError("Wide ResNet depth must satisfy (depth - 4) % 6 == 0")

        input_channels = sample_shape[0]
        blocks_per_group = (depth - 4) // 6
        widths = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]

        self.stem = nn.Conv2d(
            input_channels,
            widths[0],
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.group1 = self._make_group(
            in_channels=widths[0],
            out_channels=widths[1],
            blocks=blocks_per_group,
            stride=1,
            dropout_rate=dropout_rate,
        )
        self.group2 = self._make_group(
            in_channels=widths[1],
            out_channels=widths[2],
            blocks=blocks_per_group,
            stride=2,
            dropout_rate=dropout_rate,
        )
        self.group3 = self._make_group(
            in_channels=widths[2],
            out_channels=widths[3],
            blocks=blocks_per_group,
            stride=2,
            dropout_rate=dropout_rate,
        )
        self.norm = nn.BatchNorm2d(widths[3])
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Linear(widths[3], num_classes)

        self._initialize_parameters()

    def forward(self, inputs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return pooled embeddings and class logits."""
        outputs = self.stem(inputs)
        outputs = self.group1(outputs)
        outputs = self.group2(outputs)
        outputs = self.group3(outputs)
        outputs = self.relu(self.norm(outputs))
        embeddings = self.pool(outputs).flatten(1)
        logits = self.classifier(embeddings)
        return embeddings, logits

    def _make_group(
        self,
        *,
        in_channels: int,
        out_channels: int,
        blocks: int,
        stride: int,
        dropout_rate: float,
    ) -> nn.Sequential:
        """Build one residual group."""
        layers = [
            WideBasicBlock(
                in_channels=in_channels,
                out_channels=out_channels,
                stride=stride,
                dropout_rate=dropout_rate,
            )
        ]
        for _ in range(1, blocks):
            layers.append(
                WideBasicBlock(
                    in_channels=out_channels,
                    out_channels=out_channels,
                    stride=1,
                    dropout_rate=dropout_rate,
                )
            )
        return nn.Sequential(*layers)

    def _initialize_parameters(self) -> None:
        """Initialize convolution, batch norm, and classifier parameters."""
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)


def create_wide_resnet_28_2(
    *,
    num_classes: int,
    sample_shape: tuple[int, ...],
) -> WideResNetEmbedder:
    """Create the Wide ResNet-28-2 model used by the CIFAR-10 example."""
    return WideResNetEmbedder(
        sample_shape=sample_shape,
        depth=28,
        widen_factor=2,
        num_classes=num_classes,
        dropout_rate=0.0,
    )
