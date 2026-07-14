"""
config.py
---------
Centralized configuration for the Predictive Maintenance project.
All tunable parameters, file paths, and constants live here so that
switching datasets or hyperparameters never requires touching core code.
"""

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Directory layout
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()

DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"
LOGS_DIR = BASE_DIR / "logs"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

# Ensure all required directories exist
for _dir in [RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Dataset configuration
# ---------------------------------------------------------------------------
DATASET_NAME: str = "ai4i2020"          # Options: "ai4i2020" | "nasa_cmapss" | "azure" | "custom"
SAMPLE_DATASET_PATH: Path = DATA_DIR / "sample_dataset.csv"

# Column mapping – override per dataset if needed
COLUMN_CONFIG = {
    "ai4i2020": {
        "target": "Machine failure",
        "drop_cols": ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"],
        "categorical_cols": ["Type"],
        "feature_cols": None,   # None → use all remaining after drop
    },
    "nasa_cmapss": {
        "target": "label",
        "drop_cols": [],
        "categorical_cols": [],
        "feature_cols": None,
    },
    "azure": {
        "target": "failure",
        "drop_cols": ["datetime", "machineID"],
        "categorical_cols": [],
        "feature_cols": None,
    },
    "custom": {
        "target": "target",
        "drop_cols": [],
        "categorical_cols": [],
        "feature_cols": None,
    },
}

# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------
TEST_SIZE: float = 0.20
RANDOM_STATE: int = 42
SCALER_TYPE: str = "standard"        # "standard" | "minmax" | "robust"
OUTLIER_METHOD: str = "iqr"          # "iqr" | "zscore"
OUTLIER_THRESHOLD: float = 3.0       # z-score threshold when method == "zscore"
IQR_MULTIPLIER: float = 1.5

# ---------------------------------------------------------------------------
# Model hyperparameters (base + grid-search space)
# ---------------------------------------------------------------------------
MODEL_PARAMS = {
    "logistic_regression": {
        "C": 1.0,
        "max_iter": 1000,
        "random_state": RANDOM_STATE,
    },
    "decision_tree": {
        "max_depth": 10,
        "min_samples_split": 5,
        "random_state": RANDOM_STATE,
    },
    "random_forest": {
        "n_estimators": 200,
        "max_depth": 15,
        "min_samples_split": 4,
        "random_state": RANDOM_STATE,
        "n_jobs": -1,
    },
    "xgboost": {
        "n_estimators": 200,
        "max_depth": 6,
        "learning_rate": 0.1,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": RANDOM_STATE,
    },
}

HYPERPARAM_GRID = {
    "random_forest": {
        "n_estimators": [100, 200, 300],
        "max_depth": [10, 15, 20, None],
        "min_samples_split": [2, 5, 10],
    },
    "xgboost": {
        "n_estimators": [100, 200],
        "max_depth": [4, 6, 8],
        "learning_rate": [0.05, 0.1, 0.2],
    },
}

CROSS_VAL_FOLDS: int = 5

# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]
BEST_MODEL_METRIC: str = "f1"        # metric used to auto-select the best model

# ---------------------------------------------------------------------------
# Maintenance / RUL
# ---------------------------------------------------------------------------
MAINTENANCE_COST_PER_FAILURE: float = 15_000.0   # USD
MAINTENANCE_COST_PREVENTIVE: float = 2_500.0     # USD

RUL_ALPHA: float = 0.85              # exponential decay coefficient for RUL estimation

# Risk thresholds (probability of failure → risk level)
RISK_THRESHOLDS = {
    "LOW":      (0.00, 0.25),
    "MEDIUM":   (0.25, 0.50),
    "HIGH":     (0.50, 0.75),
    "CRITICAL": (0.75, 1.01),
}

# ---------------------------------------------------------------------------
# Saved artifact paths
# ---------------------------------------------------------------------------
MODEL_PATHS = {
    "logistic_regression": MODELS_DIR / "logistic_regression.pkl",
    "decision_tree":       MODELS_DIR / "decision_tree.pkl",
    "random_forest":       MODELS_DIR / "random_forest.pkl",
    "xgboost":             MODELS_DIR / "xgboost.pkl",
}
BEST_MODEL_PATH: Path = MODELS_DIR / "best_model.pkl"
SCALER_PATH: Path = MODELS_DIR / "scaler.pkl"
ENCODER_PATH: Path = MODELS_DIR / "encoder.pkl"

REPORT_PATHS = {
    "confusion_matrix":   REPORTS_DIR / "confusion_matrix.png",
    "feature_importance": REPORTS_DIR / "feature_importance.png",
    "roc_curve":          REPORTS_DIR / "roc_curve.png",
    "accuracy_report":    REPORTS_DIR / "accuracy_report.csv",
}

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")
LOG_FILE: Path = LOGS_DIR / "project.log"

# ---------------------------------------------------------------------------
# Streamlit dashboard
# ---------------------------------------------------------------------------
DASHBOARD_TITLE: str = "🚗 Predictive Maintenance — Autonomous Vehicles"
DASHBOARD_THEME: str = "dark"         # Streamlit uses its own theme config; kept for reference
