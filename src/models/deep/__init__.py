"""
Deep Learning models and backbones for Image Aesthetics Assessment (IAA).
"""

from src.models.deep.loss import EarthMoversDistanceLoss, AestheticHuberLoss
from src.models.deep.backbone import AestheticResNet, AestheticHead

__all__ = [
    "EarthMoversDistanceLoss",
    "AestheticHuberLoss",
    "AestheticResNet",
    "AestheticHead",
]
