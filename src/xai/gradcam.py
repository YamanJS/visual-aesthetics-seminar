"""
Grad-CAM (Gradient-weighted Class Activation Mapping) for Aesthetic Deep Networks.

Visualizes which regions in nature photographs lead the deep network to assign
high or low aesthetic scores.
Reference: Selvaraju et al., "Grad-CAM: Visual Explanations from Deep Networks", ICCV 2017.
"""

from __future__ import annotations

import logging
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)

try:
    import torch
    import torch.nn.functional as F
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class GradCAMExplainer:
    """
    Grad-CAM implementation hooking feature activations and gradients from a target conv layer.
    """

    def __init__(self, model: torch.nn.Module, target_layer: torch.nn.Module) -> None:
        if not HAS_TORCH:
            raise ImportError("PyTorch is required for GradCAMExplainer.")

        self.model = model
        self.target_layer = target_layer
        self.gradients: Optional[torch.Tensor] = None
        self.activations: Optional[torch.Tensor] = None

        self._register_hooks()

    def _register_hooks(self) -> None:
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_input, grad_output):
            self.gradients = grad_output[0].detach()

        self.target_layer.register_forward_hook(forward_hook)
        self.target_layer.register_full_backward_hook(backward_hook)

    def generate_heatmap(
        self,
        input_tensor: torch.Tensor,
        target_score_idx: Optional[int] = None,
    ) -> np.ndarray:
        """
        Generate normalized Grad-CAM heatmap [H, W] in [0.0, 1.0].
        Args:
            input_tensor: [1, C, H, W] preprocessed image tensor on correct device.
        """
        self.model.eval()
        self.model.zero_grad()

        raw_out, scores = self.model(input_tensor)

        # Target backward signal (predicted continuous aesthetic score or high class)
        if target_score_idx is not None and len(raw_out.shape) > 1:
            target_signal = raw_out[0, target_score_idx]
        else:
            target_signal = scores[0] if len(scores.shape) > 0 else scores

        target_signal.backward(retain_graph=True)

        if self.gradients is None or self.activations is None:
            raise RuntimeError("Gradients or activations were not captured. Check target_layer.")

        # Global average pooling of gradients: weights alpha_k
        # Gradients: [1, C, H_feat, W_feat]
        weights = torch.mean(self.gradients, dim=(2, 3), keepdim=True)

        # Weighted combination of forward activation maps
        cam = torch.sum(weights * self.activations, dim=1, keepdim=True)
        cam = F.relu(cam)  # Only positive influence

        # Resize CAM to input image spatial resolution
        h_in, w_in = input_tensor.shape[2], input_tensor.shape[3]
        cam = F.interpolate(cam, size=(h_in, w_in), mode="bilinear", align_corners=False)

        cam_np = cam.squeeze().cpu().numpy()

        # Min-max normalization
        cam_min, cam_max = float(np.min(cam_np)), float(np.max(cam_np))
        if cam_max - cam_min > 1e-7:
            heatmap = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            heatmap = np.zeros_like(cam_np)

        return heatmap

    @staticmethod
    def overlay_heatmap(
        img_bgr: np.ndarray,
        heatmap: np.ndarray,
        alpha: float = 0.55,
        colormap: int = cv2.COLORMAP_JET,
    ) -> np.ndarray:
        """Overlay normalized heatmap onto original BGR image."""
        h, w = img_bgr.shape[:2]
        heatmap_resized = cv2.resize(heatmap, (w, h), interpolation=cv2.INTER_LINEAR)
        heatmap_uint8 = np.uint8(255 * heatmap_resized)

        color_heatmap = cv2.applyColorMap(heatmap_uint8, colormap)
        overlay = cv2.addWeighted(img_bgr, 1.0 - alpha, color_heatmap, alpha, 0)
        return overlay
