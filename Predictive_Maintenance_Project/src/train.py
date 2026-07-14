"""
src/train.py
------------
Model training, hyperparameter tuning, cross-validation, and
automatic best-model selection.

Supported models
----------------
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost
"""

import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
)

import config
from src.logger import get_logger
from src.utils import save_object, timer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Try importing XGBoost – gracefully degrade if unavailable
# ---------------------------------------------------------------------------
try:
    from xgboost import XGBClassifier
    _XGBOOST_AVAILABLE = True
except ImportError:
    _XGBOOST_AVAILABLE = False
    logger.warning("XGBoost not installed – XGBClassifier will be skipped.")


# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

def build_model(model_name: str) -> Any:
    """
    Instantiate a classifier by name using parameters from ``config.MODEL_PARAMS``.

    Parameters
    ----------
    model_name : str
        One of 'logistic_regression', 'decision_tree', 'random_forest', 'xgboost'.

    Returns
    -------
    Sklearn-compatible estimator.
    """
    params = config.MODEL_PARAMS.get(model_name, {})

    if model_name == "logistic_regression":
        return LogisticRegression(**params)
    elif model_name == "decision_tree":
        return DecisionTreeClassifier(**params)
    elif model_name == "random_forest":
        return RandomForestClassifier(**params)
    elif model_name == "xgboost":
        if not _XGBOOST_AVAILABLE:
            raise ImportError("XGBoost is not installed. Run: pip install xgboost")
        # Remove keys unsupported by newer XGBoost versions
        xgb_params = {k: v for k, v in params.items() if k != "use_label_encoder"}
        return XGBClassifier(**xgb_params)
    else:
        raise ValueError(f"Unknown model: '{model_name}'. "
                         "Choose from: logistic_regression, decision_tree, "
                         "random_forest, xgboost.")


# ---------------------------------------------------------------------------
# Single model training
# ---------------------------------------------------------------------------

def train_model(
    model_name: str,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune_hyperparams: bool = False,
) -> Tuple[Any, float]:
    """
    Train a single model, optionally with grid-search hyperparameter tuning.

    Parameters
    ----------
    model_name : str
    X_train : pd.DataFrame
    y_train : pd.Series
    tune_hyperparams : bool
        When True, runs GridSearchCV over the grid defined in config.HYPERPARAM_GRID.

    Returns
    -------
    model : fitted estimator (best estimator when tuning is active)
    training_time : float (seconds)
    """
    logger.info("Training '%s' (tune=%s)…", model_name, tune_hyperparams)
    model = build_model(model_name)
    start = time.perf_counter()

    if tune_hyperparams and model_name in config.HYPERPARAM_GRID:
        param_grid = config.HYPERPARAM_GRID[model_name]
        cv = StratifiedKFold(n_splits=config.CROSS_VAL_FOLDS, shuffle=True,
                             random_state=config.RANDOM_STATE)
        grid_search = GridSearchCV(
            model,
            param_grid,
            cv=cv,
            scoring="f1",
            n_jobs=-1,
            verbose=0,
        )
        grid_search.fit(X_train, y_train)
        model = grid_search.best_estimator_
        logger.info("Best params for '%s': %s", model_name, grid_search.best_params_)
    else:
        model.fit(X_train, y_train)

    elapsed = time.perf_counter() - start
    logger.info("'%s' trained in %.2f s", model_name, elapsed)
    return model, elapsed


def cross_validate_model(
    model_name: str,
    X: pd.DataFrame,
    y: pd.Series,
    scoring: str = "f1",
) -> Dict[str, Any]:
    """
    Perform stratified k-fold cross-validation and return statistics.

    Returns
    -------
    dict with keys: model_name, mean, std, min, max, scores
    """
    model = build_model(model_name)
    cv = StratifiedKFold(n_splits=config.CROSS_VAL_FOLDS, shuffle=True,
                         random_state=config.RANDOM_STATE)
    scores = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)

    result = {
        "model_name": model_name,
        "scoring": scoring,
        "mean": float(scores.mean()),
        "std": float(scores.std()),
        "min": float(scores.min()),
        "max": float(scores.max()),
        "scores": scores.tolist(),
    }
    logger.info(
        "CV (%d-fold) '%s' — %s: %.4f ± %.4f",
        config.CROSS_VAL_FOLDS, model_name, scoring, result["mean"], result["std"],
    )
    return result


# ---------------------------------------------------------------------------
# Train all models
# ---------------------------------------------------------------------------

@timer
def train_all_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    tune_hyperparams: bool = False,
    save_models: bool = True,
    run_cv: bool = True,
) -> Dict[str, Any]:
    """
    Train every configured model and optionally save them to disk.

    Parameters
    ----------
    X_train : pd.DataFrame
    y_train : pd.Series
    tune_hyperparams : bool
        Apply GridSearchCV to models that have a param grid in config.
    save_models : bool
        Persist each trained model via joblib.
    run_cv : bool
        Run cross-validation and attach scores to results.

    Returns
    -------
    dict
        ``{model_name: {"model": estimator, "training_time": float,
                         "cv": dict (if run_cv)}}``
    """
    model_names = list(config.MODEL_PATHS.keys())
    if not _XGBOOST_AVAILABLE and "xgboost" in model_names:
        model_names.remove("xgboost")
        logger.warning("XGBoost excluded from training run.")

    results: Dict[str, Any] = {}

    for name in model_names:
        try:
            model, t = train_model(name, X_train, y_train, tune_hyperparams)
            entry: Dict[str, Any] = {"model": model, "training_time": round(t, 4)}

            if run_cv:
                entry["cv"] = cross_validate_model(name, X_train, y_train)

            if save_models:
                path = config.MODEL_PATHS[name]
                save_object(model, path)

            results[name] = entry

        except Exception as exc:
            logger.error("Failed to train '%s': %s", name, exc, exc_info=True)

    logger.info("Trained %d/%d models successfully.", len(results), len(model_names))
    return results


# ---------------------------------------------------------------------------
# Best model selection
# ---------------------------------------------------------------------------

def select_best_model(
    trained_results: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
    metric: str = config.BEST_MODEL_METRIC,
    save_best: bool = True,
) -> Tuple[str, Any, float]:
    """
    Evaluate all trained models on the test set and select the best one
    according to the specified metric.

    Parameters
    ----------
    trained_results : dict
        Output of ``train_all_models()``.
    X_test, y_test : held-out test set.
    metric : str
        Sklearn scoring name, e.g. 'f1', 'roc_auc', 'accuracy'.
    save_best : bool
        Persist the winner to ``config.BEST_MODEL_PATH``.

    Returns
    -------
    best_name : str
    best_model : estimator
    best_score : float
    """
    from sklearn.metrics import (
        accuracy_score, f1_score, precision_score, recall_score, roc_auc_score,
    )

    scoring_map = {
        "accuracy":  accuracy_score,
        "f1":        lambda y, yp: f1_score(y, yp, zero_division=0),
        "precision": lambda y, yp: precision_score(y, yp, zero_division=0),
        "recall":    lambda y, yp: recall_score(y, yp, zero_division=0),
        "roc_auc":   roc_auc_score,
    }
    score_fn = scoring_map.get(metric, scoring_map["f1"])

    best_name: str = ""
    best_model: Any = None
    best_score: float = -1.0

    logger.info("Selecting best model by '%s' on test set…", metric)

    for name, entry in trained_results.items():
        model = entry["model"]
        try:
            if metric == "roc_auc":
                y_score = model.predict_proba(X_test)[:, 1]
                score = score_fn(y_test, y_score)
            else:
                y_pred = model.predict(X_test)
                score = score_fn(y_test, y_pred)

            logger.info("  %-25s  %s = %.4f", name, metric, score)

            if score > best_score:
                best_score = score
                best_name = name
                best_model = model

        except Exception as exc:
            logger.warning("Could not score '%s': %s", name, exc)

    logger.info("Best model: '%s' (%s = %.4f)", best_name, metric, best_score)

    if save_best and best_model is not None:
        save_object(best_model, config.BEST_MODEL_PATH)
        logger.info("Best model saved → %s", config.BEST_MODEL_PATH)

    return best_name, best_model, best_score
