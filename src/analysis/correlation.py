"""
Statistical Correlation Analysis for Handcrafted Visual Aesthetics Features.

Computes:
- Univariate Pearson r (linear correlation) and p-value
- Univariate Spearman rho (rank-order monotonic correlation) and p-value
- Publication-ready correlation ranking plots
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import List, Optional
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr

logger = logging.getLogger(__name__)


def analyze_feature_correlations(
    df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "score_mean",
) -> pd.DataFrame:
    """
    Compute Pearson and Spearman correlations of each visual feature with the ground truth aesthetic score.
    Returns a sorted DataFrame by absolute Spearman rho.
    """
    records = []
    y = df[target_col].values.astype(np.float64)

    for col in feature_cols:
        if col not in df.columns:
            continue
        x = df[col].values.astype(np.float64)

        # Skip constant columns
        if np.std(x) < 1e-7:
            p_r, p_pval = 0.0, 1.0
            s_rho, s_pval = 0.0, 1.0
        else:
            p_r, p_pval = pearsonr(x, y)
            s_rho, s_pval = spearmanr(x, y)

        records.append({
            "feature": col,
            "spearman_rho": float(s_rho),
            "spearman_p": float(s_pval),
            "pearson_r": float(p_r),
            "pearson_p": float(p_pval),
            "abs_spearman": float(abs(s_rho)),
        })

    corr_df = pd.DataFrame(records).sort_values(by="abs_spearman", ascending=False).reset_index(drop=True)
    return corr_df


def plot_correlation_ranking(
    corr_df: pd.DataFrame,
    output_path: Optional[str | Path] = None,
    top_n: int = 15,
    title: str = "Doğa Fotoğraflarında Görsel Özelliklerin İnsan Puanlarıyla Korelasyonu",
) -> plt.Figure:
    """
    Generate an academic-style horizontal bar chart of the top feature correlations.
    """
    plot_data = corr_df.head(top_n).copy().iloc[::-1]  # Reverse for top at top

    fig, ax = plt.subplots(figsize=(10, 7), dpi=150)
    colors = ["#2D6A4F" if r >= 0 else "#C94A29" for r in plot_data["spearman_rho"]]

    bars = ax.barh(plot_data["feature"], plot_data["spearman_rho"], color=colors, height=0.65, alpha=0.9)
    ax.axvline(0, color="#1A202C", linewidth=1.0, linestyle="--", alpha=0.6)

    ax.set_xlabel("Spearman Sıralama Korelasyon Katsayısı ($\\rho$)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(title, fontsize=13, fontweight="bold", pad=12, color="#1A202C")
    ax.grid(axis="x", linestyle=":", alpha=0.6)

    # Annotate bar values
    for bar in bars:
        w = bar.get_width()
        offset = 0.01 if w >= 0 else -0.04
        ax.text(w + offset, bar.get_y() + bar.get_height() / 2, f"{w:+.3f}", va="center", ha="left" if w >= 0 else "right", fontsize=9, fontweight="bold")

    plt.tight_layout()

    if output_path:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_p, bbox_inches="tight")
        logger.info(f"Saved correlation ranking plot to {out_p}")

    return fig
