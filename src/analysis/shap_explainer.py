"""
SHAP (SHapley Additive exPlanations) for Classical Tree Models.

Generates:
- TreeExplainer SHAP values for tabular visual aesthetics features
- Global Beeswarm summary plots
- Global Mean |SHAP| feature importance bar charts
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

logger = logging.getLogger(__name__)


def explain_with_shap(
    model: Any,
    X_df: pd.DataFrame,
    output_dir: Optional[str | Path] = None,
    prefix: str = "rf",
) -> Dict[str, float]:
    """
    Run SHAP TreeExplainer on a tree-based regressor/classifier (Random Forest or LightGBM).
    Generates and saves:
      - {prefix}_shap_beeswarm.png
      - {prefix}_shap_importance_bar.png
    Returns dictionary mapping feature_name -> mean(|SHAP|).
    """
    logger.info(f"Computing SHAP values for {len(X_df)} samples using TreeExplainer...")

    # TreeExplainer is fast and exact for tree ensembles
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_df)

    # In regression, shap_values is an array of shape (N, D)
    # In binary classification, it might be a list of 2 arrays or 3D array
    if isinstance(shap_values, list):
        vals = shap_values[1]  # Positive class for classification
    elif len(shap_values.shape) == 3:
        vals = shap_values[:, :, 1]
    else:
        vals = shap_values

    # Mean absolute SHAP value per feature
    mean_abs_shap = np.mean(np.abs(vals), axis=0)
    importance_dict = {
        col: float(val) for col, val in zip(X_df.columns, mean_abs_shap)
    }
    # Sort descending
    importance_dict = dict(sorted(importance_dict.items(), key=lambda item: item[1], reverse=True))

    if output_dir:
        out_d = Path(output_dir)
        out_d.mkdir(parents=True, exist_ok=True)

        # 1. Beeswarm summary plot
        plt.figure(figsize=(10, 7), dpi=150)
        shap.summary_plot(vals, X_df, show=False, max_display=15)
        plt.title("SHAP Değerleri: Doğa Estetiğini Artıran/Azaltan Özellikler", fontsize=12, fontweight="bold", pad=10)
        plt.tight_layout()
        beeswarm_path = out_d / f"{prefix}_shap_beeswarm.png"
        plt.savefig(beeswarm_path, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP beeswarm plot to {beeswarm_path}")

        # 2. Bar plot of mean |SHAP| values
        plt.figure(figsize=(9, 6), dpi=150)
        top_features = list(importance_dict.keys())[:15]
        top_values = [importance_dict[f] for f in top_features]

        plt.barh(top_features[::-1], top_values[::-1], color="#2D6A4F", height=0.65, alpha=0.9)
        plt.xlabel("Ortalama |SHAP Değeri| (Model Çıktısına Katkı)", fontsize=10, fontweight="bold", labelpad=8)
        plt.title(f"Genel Özellik Önemi ({prefix.upper()} Modeli)", fontsize=12, fontweight="bold", pad=10)
        plt.grid(axis="x", linestyle=":", alpha=0.6)
        plt.tight_layout()
        bar_path = out_d / f"{prefix}_shap_importance_bar.png"
        plt.savefig(bar_path, bbox_inches="tight")
        plt.close()
        logger.info(f"Saved SHAP importance bar chart to {bar_path}")

    return importance_dict
