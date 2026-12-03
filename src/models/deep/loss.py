"""
Custom Loss Functions for Computational Aesthetic Evaluation.

Includes:
- Earth Mover's Distance (EMD) Loss (Wasserstein-1 distance over ordered 10-bin score distributions)
  Reference: Talebi & Milanfar, "NIMA: Neural Image Assessment", IEEE TIP 2018.
- Aesthetic Huber Loss for continuous score regression robust to outliers.
"""

from __future__ import annotations

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class EarthMoversDistanceLoss(nn.Module):
        """
        Earth Mover's Distance (EMD) loss for ordered 10-bin score distributions.
        L(p, q) = (1/N * sum_{k=1}^N |CDF_p(k) - CDF_q(k)|^r )^(1/r)
        """

        def __init__(self, r: int = 2) -> None:
            super().__init__()
            self.r = r

        def forward(self, p_pred: torch.Tensor, p_true: torch.Tensor) -> torch.Tensor:
            """
            Args:
                p_pred: Predicted probability distribution [Batch, 10] (after Softmax)
                p_true: Ground truth probability distribution [Batch, 10]
            """
            cdf_pred = torch.cumsum(p_pred, dim=-1)
            cdf_true = torch.cumsum(p_true, dim=-1)

            diff = torch.abs(cdf_pred - cdf_true)
            if self.r == 1:
                loss = torch.mean(diff)
            else:
                loss = torch.mean(torch.pow(diff, self.r)) ** (1.0 / self.r)

            return loss

    class AestheticHuberLoss(nn.Module):
        """Smooth L1 / Huber loss for continuous aesthetic score regression."""

        def __init__(self, delta: float = 0.5) -> None:
            super().__init__()
            self.delta = delta

        def forward(self, y_pred: torch.Tensor, y_true: torch.Tensor) -> torch.Tensor:
            return F.huber_loss(y_pred.squeeze(), y_true.squeeze(), delta=self.delta)

else:
    class EarthMoversDistanceLoss:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for EarthMoversDistanceLoss. Install torch to use this module.")

    class AestheticHuberLoss:  # type: ignore
        def __init__(self, *args, **kwargs):
            raise ImportError("PyTorch is required for AestheticHuberLoss. Install torch to use this module.")
