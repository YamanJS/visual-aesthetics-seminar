"""
Classical Machine Learning Binary Aesthetic Classifiers.

Evaluates:
- Logistic Regression (L2 baseline)
- Support Vector Classifier (SVC with RBF kernel)
- Random Forest Classifier
- LightGBM Classifier

Metrics:
- Classification Accuracy
- ROC-AUC
- F1-Score
- Precision & Recall
"""

from __future__ import annotations

import logging
from typing import Any, Dict, List, Tuple
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

logger = logging.getLogger(__name__)


def get_classifier_models(random_state: int = 42) -> Dict[str, Any]:
    """Return dictionary of classifier pipelines with preprocessors."""
    return {
        "Logistic Regression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(C=1.0, random_state=random_state)),
        ]),
        "SVC (RBF)": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", SVC(C=1.0, kernel="rbf", probability=True, random_state=random_state)),
        ]),
        "Random Forest": RandomForestClassifier(
            n_estimators=100, max_depth=8, min_samples_split=4, random_state=random_state, n_jobs=-1
        ),
        "LightGBM": lgb.LGBMClassifier(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            num_leaves=15,
            random_state=random_state,
            verbosity=-1,
        ),
    }


def compute_classification_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None) -> Dict[str, float]:
    """Compute standard binary classification benchmarks."""
    acc = float(accuracy_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    prec = float(precision_score(y_true, y_pred, zero_division=0))
    rec = float(recall_score(y_true, y_pred, zero_division=0))

    auc = 0.5
    if y_prob is not None and len(np.unique(y_true)) > 1:
        try:
            auc = float(roc_auc_score(y_true, y_prob))
        except Exception:
            auc = 0.5

    return {
        "Accuracy": round(acc, 4),
        "ROC_AUC": round(auc, 4),
        "F1": round(f1, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
    }


def train_and_evaluate_classifiers(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_cols: List[str],
    target_col: str = "label_binary",
    random_state: int = 42,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Any]]:
    """
    Train all classifiers on train_df and evaluate on test_df.
    """
    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values.astype(np.int64)

    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values.astype(np.int64)

    models = get_classifier_models(random_state=random_state)
    results: Dict[str, Dict[str, float]] = {}
    fitted_models: Dict[str, Any] = {}

    for name, model in models.items():
        logger.info(f"Training classifier: {name} on {len(X_train)} samples...")
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        else:
            y_prob = None

        metrics = compute_classification_metrics(y_test, y_pred, y_prob)
        results[name] = metrics
        fitted_models[name] = model
        logger.info(f"[{name}] Accuracy={metrics['Accuracy']:.4f}, ROC-AUC={metrics['ROC_AUC']:.4f}, F1={metrics['F1']:.4f}")

    return results, fitted_models
