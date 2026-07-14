"""
src/evaluate.py
---------------
Model evaluation utilities:
  - Per-model metrics (accuracy, precision, recall, F1, ROC-AUC)
  - Cross-validation summary
  - Classification report
  - Confusion matrix
  - ROC curve data
  - Full report generation (CSV + PNG artefacts)
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    auc,
)

import config
from src.logger import get_logger
from src.utils import timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Single-model evaluation
# ---------------------------------------------------------------------------

def evaluate_model(
    model: Any,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    model_name: str = "model",
) -> Dict[str, Any]:
    """
    Compute the full suite of evaluation metrics for a trained model.

    Parameters
    ----------
    model : fitted sklearn-compatible estimator
    X_test : pd.DataFrame
    y_test : pd.Series
    model_name : str
        Label used in log messages and returned dict.

    Returns
    -------
    dict
        Keys: model_name, accuracy, precision, recall, f1, roc_auc,
              confusion_matrix, classification_report, y_pred, y_prob
    """
    y_pred = model.predict(X_test)

    # Probability scores (use decision_function as fallback)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        scores = model.decision_function(X_test)
        y_prob = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    else:
        y_prob = y_pred.astype(float)

    accuracy  = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall    = recall_score(y_test, y_pred, zero_division=0)
    f1        = f1_score(y_test, y_pred, zero_division=0)

    try:
        roc_auc = roc_auc_score(y_test, y_prob)
    except ValueError:
        roc_auc = float("nan")

    cm       = confusion_matrix(y_test, y_pred)
    report   = classification_report(y_test, y_pred, zero_division=0)

    result = {
        "model_name":            model_name,
        "accuracy":              round(accuracy,  4),
        "precision":             round(precision, 4),
        "recall":                round(recall,    4),
        "f1":                    round(f1,        4),
        "roc_auc":               round(roc_auc,   4),
        "confusion_matrix":      cm,
        "classification_report": report,
        "y_pred":                y_pred,
        "y_prob":                y_prob,
    }

    logger.info(
        "%-25s  Acc=%.4f  P=%.4f  R=%.4f  F1=%.4f  AUC=%.4f",
        model_name, accuracy, precision, recall, f1, roc_auc,
    )
    return result


# ---------------------------------------------------------------------------
# Multi-model comparison
# ---------------------------------------------------------------------------

@timer
def evaluate_all_models(
    trained_results: Dict[str, Any],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> pd.DataFrame:
    """
    Evaluate every model in ``trained_results`` and return a comparison table.

    Parameters
    ----------
    trained_results : dict
        Output of ``train_all_models()``.
    X_test, y_test : held-out test set.

    Returns
    -------
    pd.DataFrame
        Index = model name; columns = evaluation metrics + training_time.
    """
    rows = []
    for name, entry in trained_results.items():
        metrics = evaluate_model(entry["model"], X_test, y_test, name)
        row = {k: metrics[k] for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}
        row["training_time"] = entry.get("training_time", float("nan"))

        if "cv" in entry:
            cv = entry["cv"]
            row["cv_mean_f1"] = round(cv["mean"], 4)
            row["cv_std_f1"]  = round(cv["std"],  4)

        rows.append((name, row))

    metrics_df = pd.DataFrame(
        [r for _, r in rows],
        index=[n for n, _ in rows],
    )
    metrics_df.index.name = "model"
    logger.info("Model comparison table:\n%s", metrics_df.to_string())
    return metrics_df


# ---------------------------------------------------------------------------
# Full report generation
# ---------------------------------------------------------------------------

@timer
def generate_full_report(
    trained_results: Dict[str, Any],
    best_name: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_names: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """
    Generate all evaluation plots and a CSV summary for the best model
    and all competing models.

    Parameters
    ----------
    trained_results : dict
        Output of ``train_all_models()``.
    best_name : str
        Key in ``trained_results`` that identifies the best model.
    X_test, y_test : held-out test set.
    feature_names : list of str, optional
        Names for X_test columns (used for feature importance plot).

    Returns
    -------
    dict
        ``{model_name: metrics_dict, "comparison_df": pd.DataFrame}``
    """
    from src.visualization import (
        plot_confusion_matrix,
        plot_feature_importance,
        plot_roc_curves,
        plot_model_comparison,
    )

    logger.info("=== Generating Full Evaluation Report ===")

    all_metrics: Dict[str, Any] = {}
    roc_data: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for name, entry in trained_results.items():
        m = evaluate_model(entry["model"], X_test, y_test, name)
        all_metrics[name] = m
        roc_data[name] = (m["y_prob"] if hasattr(m["y_prob"], "__len__") else y_test.values,
                          m["y_prob"])

    # ── Confusion matrix for best model ──────────────────────────────────
    best_metrics = all_metrics.get(best_name)
    if best_metrics:
        plot_confusion_matrix(
            y_test.values,
            best_metrics["y_pred"],
            model_name=best_name,
            save_path=config.REPORT_PATHS["confusion_matrix"],
        )

    # ── ROC curves (all models) ──────────────────────────────────────────
    plot_roc_curves(
        {name: (y_test.values, m["y_prob"]) for name, m in all_metrics.items()},
        save_path=config.REPORT_PATHS["roc_curve"],
    )

    # ── Feature importance for best model ────────────────────────────────
    best_model = trained_results[best_name]["model"]
    f_names = feature_names or list(X_test.columns)

    importances: Optional[np.ndarray] = None
    if hasattr(best_model, "feature_importances_"):
        importances = best_model.feature_importances_
    elif hasattr(best_model, "coef_"):
        importances = np.abs(best_model.coef_[0])

    if importances is not None and len(importances) == len(f_names):
        plot_feature_importance(
            importances,
            f_names,
            model_name=best_name,
            save_path=config.REPORT_PATHS["feature_importance"],
        )

    # ── Accuracy CSV report ──────────────────────────────────────────────
    comparison_df = pd.DataFrame(
        [
            {
                "model":         name,
                "accuracy":      m["accuracy"],
                "precision":     m["precision"],
                "recall":        m["recall"],
                "f1":            m["f1"],
                "roc_auc":       m["roc_auc"],
                "training_time": trained_results[name].get("training_time", ""),
            }
            for name, m in all_metrics.items()
        ]
    ).set_index("model")

    comparison_df.to_csv(config.REPORT_PATHS["accuracy_report"])
    logger.info("Accuracy report saved → %s", config.REPORT_PATHS["accuracy_report"])

    # ── Model comparison chart ───────────────────────────────────────────
    plot_model_comparison(
        comparison_df[["accuracy", "precision", "recall", "f1", "roc_auc"]],
        save_path=config.REPORTS_DIR / "model_comparison.png",
    )

    all_metrics["comparison_df"] = comparison_df
    logger.info("=== Report generation complete ===")
    return all_metrics
