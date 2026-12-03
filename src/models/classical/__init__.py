"""
Classical machine learning regressors and classifiers for handcrafted aesthetic features.
"""

from src.models.classical.regressors import train_and_evaluate_regressors, get_regressor_models
from src.models.classical.classifiers import train_and_evaluate_classifiers, get_classifier_models

__all__ = [
    "train_and_evaluate_regressors",
    "get_regressor_models",
    "train_and_evaluate_classifiers",
    "get_classifier_models",
]
