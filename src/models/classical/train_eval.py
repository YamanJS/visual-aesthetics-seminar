"""
Master Training, Evaluation and Explainability CLI for Classical Aesthetics Models.

Executes:
1. Univariate Correlation Analysis (Pearson & Spearman)
2. Continuous Regressor Benchmarking (Ridge, SVR, Random Forest, LightGBM)
3. Binary Classifier Benchmarking (Logistic Regression, SVC, Random Forest, LightGBM)
4. SHAP Feature Importance Explanations
5. Generates high-res publication figures for OpenSlide presentations and seminar poster.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import List

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd

from src.analysis.correlation import analyze_feature_correlations, plot_correlation_ranking
from src.analysis.shap_explainer import explain_with_shap
from src.features.extractor import VisualFeatureExtractor
from src.models.classical.classifiers import train_and_evaluate_classifiers
from src.models.classical.regressors import train_and_evaluate_regressors

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def run_pipeline(
    train_parquet: str | Path,
    test_parquet: str | Path,
    figures_dir: str | Path = "data/figures",
    output_metrics_json: str | Path = "data/processed/classical_benchmark_results.json",
    random_state: int = 42,
) -> None:
    train_path = Path(train_parquet)
    test_path = Path(test_parquet)
    fig_dir = Path(figures_dir)
    fig_dir.mkdir(parents=True, exist_ok=True)

    logger.info(f"Loading training data from {train_path}...")
    train_df = pd.read_parquet(train_path)
    logger.info(f"Loading test data from {test_path}...")
    test_df = pd.read_parquet(test_path)

    extractor = VisualFeatureExtractor()
    feature_cols = [c for c in extractor.feature_names if c in train_df.columns and c in test_df.columns]
    logger.info(f"Identified {len(feature_cols)} handcrafted features for modeling.")

    # 1. Feature Correlation Analysis
    logger.info("--- Step 1: Feature Correlation Analysis ---")
    corr_df = analyze_feature_correlations(train_df, feature_cols, target_col="score_mean")
    corr_plot_path = fig_dir / "feature_correlations.png"
    plot_correlation_ranking(corr_df, output_path=corr_plot_path)

    # 2. Regressor Benchmarking
    logger.info("--- Step 2: Continuous Regressor Benchmarking ---")
    reg_metrics, reg_models = train_and_evaluate_regressors(
        train_df, test_df, feature_cols, target_col="score_mean", random_state=random_state
    )

    # 3. Classifier Benchmarking
    logger.info("--- Step 3: Binary Classifier Benchmarking ---")
    clf_metrics, clf_models = train_and_evaluate_classifiers(
        train_df, test_df, feature_cols, target_col="label_binary", random_state=random_state
    )

    # 4. SHAP Explainability (on Random Forest Regressor)
    logger.info("--- Step 4: SHAP Explainability Analysis ---")
    rf_reg = reg_models.get("Random Forest")
    if rf_reg is not None:
        X_test_df = test_df[feature_cols].copy()
        explain_with_shap(rf_reg, X_test_df, output_dir=fig_dir, prefix="rf_reg")

    # 5. Summarize and Save JSON
    benchmark_summary = {
        "dataset_stats": {
            "train_samples": len(train_df),
            "test_samples": len(test_df),
            "feature_count": len(feature_cols),
        },
        "regression_results": reg_metrics,
        "classification_results": clf_metrics,
        "top_correlations": corr_df.head(10).to_dict(orient="records"),
    }

    out_json = Path(output_metrics_json)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(benchmark_summary, f, indent=2)

    logger.info(f"Successfully saved benchmark metrics to {out_json}")
    logger.info("Pipeline completed successfully!")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run classical modeling and SHAP pipeline.")
    parser.add_argument("--train-parquet", type=str, default="data/test_processed/train_features.parquet")
    parser.add_argument("--test-parquet", type=str, default="data/test_processed/test_features.parquet")
    parser.add_argument("--figures-dir", type=str, default="data/figures")
    parser.add_argument("--output-json", type=str, default="data/processed/classical_benchmark_results.json")
    parser.add_argument("--seed", type=int, default=42)

    args = parser.parse_args()
    run_pipeline(
        train_parquet=args.train_parquet,
        test_parquet=args.test_parquet,
        figures_dir=args.figures_dir,
        output_metrics_json=args.output_json,
        random_state=args.seed,
    )


if __name__ == "__main__":
    main()
