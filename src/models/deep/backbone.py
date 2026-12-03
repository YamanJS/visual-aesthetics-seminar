"""
Deep Learning Backbones for Aesthetic Assessment.

Supports:
- ResNet-50 / ResNet-18 ImageNet pre-trained backbones
- Multiple prediction heads:
  1. 'distribution': NIMA-style 10-bin probability output with expected score calculation
  2. 'regression': Direct continuous score prediction [1.0, 10.0]
  3. 'classification': Binary high/low aesthetics
- Feature vector extraction for multimodal tabular-deep fusion
- Target layer hook for Grad-CAM explainability
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn as nn
    import torchvision.models as models
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class AestheticHead(nn.Module):
        """Custom projection head for aesthetics evaluation."""

        def __init__(self, in_features: int, mode: str = "distribution", dropout: float = 0.3) -> None:
            super().__init__()
            self.mode = mode

            if mode == "distribution":
                out_features = 10
            elif mode == "regression":
                out_features = 1
            elif mode == "classification":
                out_features = 2
            else:
                raise ValueError(f"Unknown mode: {mode}. Choose distribution, regression, or classification.")

            self.net = nn.Sequential(
                nn.Dropout(p=dropout),
                nn.Linear(in_features, 256),
                nn.BatchNorm1d(256),
                nn.ReLU(inplace=True),
                nn.Dropout(p=dropout / 2.0),
                nn.Linear(256, out_features),
            )

            # Fixed ratings tensor [1.0, 2.0, ..., 10.0] for expected score calculation
            self.register_buffer("ratings", torch.arange(1, 11, dtype=torch.float32))

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Returns:
                raw_out: Raw logits or distribution
                score: Expected continuous aesthetic score [Batch]
            """
            logits = self.net(x)

            if self.mode == "distribution":
                probs = torch.softmax(logits, dim=-1)
                # Expected value: sum_{i=1}^{10} i * P(score=i)
                expected_score = torch.sum(probs * self.ratings, dim=-1)
                return probs, expected_score
            elif self.mode == "regression":
                score = logits.squeeze(-1)
                return score, score
            elif self.mode == "classification":
                probs = torch.softmax(logits, dim=-1)
                score = probs[:, 1]  # Probability of high aesthetics
                return logits, score

    class AestheticResNet(nn.Module):
        """Pre-trained ResNet with customizable aesthetics head."""

        def __init__(
            self,
            architecture: str = "resnet50",
            mode: str = "distribution",
            pretrained: bool = True,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.mode = mode

            if architecture == "resnet50":
                weights = models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
                base_model = models.resnet50(weights=weights)
                in_feat = base_model.fc.in_features
            elif architecture == "resnet18":
                weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
                base_model = models.resnet18(weights=weights)
                in_feat = base_model.fc.in_features
            else:
                raise ValueError(f"Unsupported architecture: {architecture}")

            # Backbone up to avgpool
            self.conv1 = base_model.conv1
            self.bn1 = base_model.bn1
            self.relu = base_model.relu
            self.maxpool = base_model.maxpool

            self.layer1 = base_model.layer1
            self.layer2 = base_model.layer2
            self.layer3 = base_model.layer3
            self.layer4 = base_model.layer4
            self.avgpool = base_model.avgpool

            self.head = AestheticHead(in_features=in_feat, mode=mode, dropout=dropout)

        def forward_features(self, x: torch.Tensor) -> torch.Tensor:
            x = self.conv1(x)
            x = self.bn1(x)
            x = self.relu(x)
            x = self.maxpool(x)

            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)

            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return x

        def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
            feats = self.forward_features(x)
            return self.head(feats)

        def get_cam_target_layer(self) -> nn.Module:
            """Return the final convolutional layer for Grad-CAM."""
            return self.layer4[-1]

else:
    class AestheticResNet:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch & Torchvision are required for AestheticResNet.")
