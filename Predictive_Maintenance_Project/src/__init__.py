"""
src/__init__.py
---------------
Package initialiser for the Predictive Maintenance source library.
Exposes the most commonly used public symbols so callers can do:

    from src import DataLoader, preprocess_pipeline, train_all_models
"""

from src.data_loader import DataLoader
from src.preprocessing import preprocess_pipeline
from src.feature_engineering import engineer_features
from src.train import train_all_models, select_best_model
from src.evaluate import evaluate_model, generate_full_report
from src.predict import MaintenancePredictor
from src.logger import get_logger

__all__ = [
    "DataLoader",
    "preprocess_pipeline",
    "engineer_features",
    "train_all_models",
    "select_best_model",
    "evaluate_model",
    "generate_full_report",
    "MaintenancePredictor",
    "get_logger",
]
