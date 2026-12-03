"""
Explainable Artificial Intelligence (XAI) package for Computational Aesthetics.
Includes Grad-CAM visual explanations and Photographic Rule Alignment metrics.
"""

from src.xai.gradcam import GradCAMExplainer
from src.xai.rule_alignment import analyze_rule_alignment, plot_gradcam_rule_composite

__all__ = [
    "GradCAMExplainer",
    "analyze_rule_alignment",
    "plot_gradcam_rule_composite",
]
