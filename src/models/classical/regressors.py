"""
Classical Machine Learning Continuous Score Regressors.

Evaluates:
- Ridge Regression (L2 linear baseline)
- Support Vector Regression (SVR with RBF kernel)
- Random Forest Regressor
- LightGBM Regressor

Metrics:
- Pearson Linear Correlation Coefficient (r)
- Spearman Rank Correlation Coefficient (rho)
- Root Mean Squared Error (RMSE)
- Mean Absolute Error (MAE)
- Coefficient of Determination (R^2)
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

logger = logging.getLogger(__name__)


def get_regressor_models(random_state: int = 42) -> Dict[str, Any]:
    """Return dictionary of regressor pipelines with preprocessors."""
    return {
        "Ridge": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", Ridge(alpha=1.0, random_state=random_state)),
        ]),
        "SVR (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("regressor", SVR(C=1.0, epsilon=0.1, kernel="rbf")),
        ]),
        "Random Forest": RandomForestRegressor(
            n_estimators=100, max_depth=8, min_samples_split=4, random_state=random_state, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=15,
            random_state=random_state,
            verbosity=-1,
        ),
    }


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Compute standard computational aesthetics regression benchmarks."""
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))

    # Pearson r
    if np.std(y_pred) > 1e-6 and np.std(y_true) > 1e-6:
        p_r, _ = pearsonr(y_true, y_pred)
        s_rho, _ = spearmanr(y_true, y_pred)
    else:
        p_r, s_rho = 0.0, 0.0

    return {
        "Pearson_r": round(float(p_r), 4),
        "Spearman_rho": round(float(s_rho), 4),
        "RMSE": round(rmse, 4),
        "MAE": round(mae, 4),
        "R2": round(r2, 4),
    }


def train_and_evaluate_regressors(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "score_mean",
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    """
    Train all regressors on train_df and evaluate on test_df.
    Returns:
        metrics_dict: Dict mapping model_name -> metric dictionary
        fitted_models: Dict mapping model_name -> fitted model object
    """
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values.astype(np.float32)

    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values.astype(np.float32)

    models = get_regressor_models(random_state=random_state)
    results: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, Any] = {}

    for name, model in models.items():
        logger.info(f"Training regressor: {name} on {len(X_train)} samples...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        metrics = compute_regression_metrics(y_test, y_pred)
        results[name] = metrics
        fitted_models[name] = model
        logger.info(f"[{name}] Pearson r={metrics['Pearson_r']:.4f}, Spearman rho={metrics['Spearman_rho']:.4f}, RMSE={metrics['RMSE']:.4f}")

    return results, fitted_models
