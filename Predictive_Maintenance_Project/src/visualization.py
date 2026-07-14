"""
src/visualization.py
--------------------
All plotting utilities for EDA, model evaluation, and dashboard charts.
Uses Matplotlib for static reports and Plotly for interactive charts.
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")   # non-interactive backend for server environments
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.metrics import ConfusionMatrixDisplay, roc_curve, auc

import config
from src.logger import get_logger

logger = get_logger(__name__)

# Shared colour palette
_PALETTE = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728",
            "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"]
_RISK_COLOURS = {"LOW": "#2ecc71", "MEDIUM": "#f1c40f",
                 "HIGH": "#e67e22", "CRITICAL": "#e74c3c"}


# ---------------------------------------------------------------------------
# Static Matplotlib helpers
# ---------------------------------------------------------------------------

def _save_or_show(fig: plt.Figure, save_path: Optional[Path]) -> None:
    if save_path:
        fig.savefig(save_path, bbox_inches="tight", dpi=150)
        logger.info("Figure saved → %s", save_path)
    plt.close(fig)


def plot_class_distribution(
    y: pd.Series,
    title: str = "Target Class Distribution",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Bar chart of class frequencies."""
    counts = y.value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(6, 4))
    bars = ax.bar(
        [f"Class {c}" for c in counts.index],
        counts.values,
        color=_PALETTE[:len(counts)],
        edgecolor="white",
    )
    ax.bar_label(bars, fmt="%d")
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel("Count")
    ax.set_xlabel("Class")
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_correlation_matrix(
    df: pd.DataFrame,
    title: str = "Feature Correlation Matrix",
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Heatmap of Pearson correlations."""
    numeric = df.select_dtypes(include=[np.number])
    corr = numeric.corr()

    fig, ax = plt.subplots(figsize=(max(8, len(corr.columns)), max(6, len(corr.columns) - 2)))
    im = ax.imshow(corr.values, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ticks = list(range(len(corr.columns)))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(corr.columns, rotation=45, ha="right", fontsize=8)
    ax.set_yticklabels(corr.columns, fontsize=8)
    ax.set_title(title, fontsize=14, fontweight="bold")

    # Annotate cells
    for i in range(len(corr)):
        for j in range(len(corr.columns)):
            val = corr.iloc[i, j]
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color="black" if abs(val) < 0.7 else "white")

    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_feature_distributions(
    df: pd.DataFrame,
    target_col: Optional[str] = None,
    max_features: int = 12,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Grid of histograms for numeric features, optionally colour-split by target."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col and target_col in numeric:
        numeric.remove(target_col)
    features = numeric[:max_features]

    n_cols = 4
    n_rows = int(np.ceil(len(features) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows))
    axes = axes.flatten()

    for i, feat in enumerate(features):
        ax = axes[i]
        if target_col and target_col in df.columns:
            for cls, colour in zip(sorted(df[target_col].unique()), _PALETTE):
                subset = df[df[target_col] == cls][feat].dropna()
                ax.hist(subset, bins=30, alpha=0.6, color=colour, label=f"Class {cls}")
            ax.legend(fontsize=7)
        else:
            ax.hist(df[feat].dropna(), bins=30, color=_PALETTE[0], alpha=0.8)
        ax.set_title(feat, fontsize=9)
        ax.set_xlabel("")
        ax.tick_params(labelsize=7)

    for j in range(len(features), len(axes)):
        axes[j].set_visible(False)

    fig.suptitle("Feature Distributions", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    model_name: str = "Model",
    top_n: int = 20,
    save_path: Optional[Path] = config.REPORT_PATHS["feature_importance"],
) -> plt.Figure:
    """Horizontal bar chart of top-N feature importances."""
    pairs = sorted(zip(importances, feature_names), reverse=True)[:top_n]
    imps, names = zip(*pairs) if pairs else ([], [])

    fig, ax = plt.subplots(figsize=(9, max(4, len(names) * 0.4)))
    colours = plt.cm.Blues(np.linspace(0.4, 0.9, len(names)))[::-1]
    bars = ax.barh(range(len(names)), imps, color=colours, edgecolor="white")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel("Importance Score")
    ax.set_title(f"Top-{top_n} Feature Importances — {model_name}", fontsize=13, fontweight="bold")
    ax.bar_label(bars, fmt="%.4f", padding=2, fontsize=7)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save_path: Optional[Path] = config.REPORT_PATHS["confusion_matrix"],
) -> plt.Figure:
    """Confusion matrix with counts and normalised percentages."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, normalise, subtitle in zip(
        axes,
        [None, "true"],
        ["Raw Counts", "Normalised (row)"],
    ):
        disp = ConfusionMatrixDisplay.from_predictions(
            y_true, y_pred,
            normalize=normalise,
            ax=ax,
            cmap="Blues",
            colorbar=False,
        )
        ax.set_title(f"{model_name} — {subtitle}", fontsize=12, fontweight="bold")

    fig.suptitle("Confusion Matrix", fontsize=14, fontweight="bold")
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_roc_curves(
    models_data: Dict[str, Tuple[np.ndarray, np.ndarray]],
    save_path: Optional[Path] = config.REPORT_PATHS["roc_curve"],
) -> plt.Figure:
    """
    Overlay ROC curves for multiple models.

    Parameters
    ----------
    models_data : dict
        ``{model_name: (y_true, y_score)}``
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random (AUC = 0.50)")

    for (name, (y_true, y_score)), colour in zip(models_data.items(), _PALETTE):
        fpr, tpr, _ = roc_curve(y_true, y_score)
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colour, lw=2, label=f"{name} (AUC = {roc_auc:.3f})")

    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — Model Comparison", fontsize=14, fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_model_comparison(
    metrics_df: pd.DataFrame,
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """
    Grouped bar chart comparing models across evaluation metrics.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Columns: metric names; index: model names.
    """
    metric_cols = [c for c in metrics_df.columns if c not in ("model", "training_time")]
    n_models = len(metrics_df)
    x = np.arange(len(metric_cols))
    width = 0.8 / n_models

    fig, ax = plt.subplots(figsize=(12, 6))
    for i, (_, row) in enumerate(metrics_df.iterrows()):
        model_name = row.name if metrics_df.index.name != "model" else row.get("model", f"Model {i}")
        ax.bar(
            x + i * width,
            [row.get(m, 0) for m in metric_cols],
            width,
            label=str(model_name),
            color=_PALETTE[i % len(_PALETTE)],
            edgecolor="white",
        )

    ax.set_xticks(x + width * (n_models - 1) / 2)
    ax.set_xticklabels(metric_cols, fontsize=11)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison", fontsize=14, fontweight="bold")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


def plot_cv_scores(
    cv_results: Dict[str, List[float]],
    save_path: Optional[Path] = None,
) -> plt.Figure:
    """Box plot of cross-validation scores per model."""
    fig, ax = plt.subplots(figsize=(10, 5))
    data = [scores for scores in cv_results.values()]
    labels = list(cv_results.keys())

    bp = ax.boxplot(data, patch_artist=True, notch=False)
    for patch, colour in zip(bp["boxes"], _PALETTE):
        patch.set_facecolor(colour)
        patch.set_alpha(0.7)

    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("CV Score")
    ax.set_title("Cross-Validation Score Distribution", fontsize=14, fontweight="bold")
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save_or_show(fig, save_path)
    return fig


# ---------------------------------------------------------------------------
# Interactive Plotly charts (used in the Streamlit dashboard)
# ---------------------------------------------------------------------------

def plotly_feature_importance(
    importances: np.ndarray,
    feature_names: List[str],
    top_n: int = 15,
) -> go.Figure:
    """Interactive horizontal bar chart of feature importances."""
    pairs = sorted(zip(importances, feature_names), reverse=True)[:top_n]
    imps, names = zip(*pairs) if pairs else ([], [])

    fig = go.Figure(go.Bar(
        x=list(imps),
        y=list(names),
        orientation="h",
        marker=dict(
            color=list(imps),
            colorscale="Blues",
            showscale=True,
        ),
    ))
    fig.update_layout(
        title=f"Top-{top_n} Feature Importances",
        xaxis_title="Importance",
        yaxis=dict(autorange="reversed"),
        template="plotly_dark",
        height=500,
    )
    return fig


def plotly_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
) -> go.Figure:
    """Interactive confusion-matrix heatmap."""
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(y_true, y_pred)
    _labels = labels or [str(i) for i in range(cm.shape[0])]

    fig = px.imshow(
        cm,
        labels=dict(x="Predicted", y="Actual", color="Count"),
        x=_labels,
        y=_labels,
        color_continuous_scale="Blues",
        text_auto=True,
        title="Confusion Matrix",
    )
    fig.update_layout(template="plotly_dark")
    return fig


def plotly_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    model_name: str = "Model",
) -> go.Figure:
    """Interactive ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    roc_auc = auc(fpr, tpr)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines",
                             line=dict(dash="dash", color="gray"),
                             name="Random (AUC=0.50)"))
    fig.add_trace(go.Scatter(x=list(fpr), y=list(tpr), mode="lines",
                             line=dict(color="#1f77b4", width=2),
                             name=f"{model_name} (AUC={roc_auc:.3f})"))
    fig.update_layout(
        title="ROC Curve",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate",
        template="plotly_dark",
        legend=dict(x=0.7, y=0.1),
    )
    return fig


def plotly_risk_gauge(prob_failure: float) -> go.Figure:
    """Gauge chart showing failure probability as a risk indicator."""
    from src.utils import compute_risk_level
    risk = compute_risk_level(prob_failure)
    colour = _RISK_COLOURS.get(risk, "#e74c3c")

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=round(prob_failure * 100, 1),
        number={"suffix": "%", "font": {"size": 32}},
        title={"text": f"Risk Level: <b>{risk}</b>", "font": {"size": 18}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": colour},
            "steps": [
                {"range": [0, 25],  "color": "#2ecc71"},
                {"range": [25, 50], "color": "#f1c40f"},
                {"range": [50, 75], "color": "#e67e22"},
                {"range": [75, 100],"color": "#e74c3c"},
            ],
            "threshold": {
                "line": {"color": "white", "width": 3},
                "thickness": 0.8,
                "value": prob_failure * 100,
            },
        },
    ))
    fig.update_layout(
        template="plotly_dark",
        height=300,
        margin=dict(t=60, b=20, l=20, r=20),
    )
    return fig


def plotly_model_comparison(metrics_df: pd.DataFrame) -> go.Figure:
    """Interactive grouped bar chart comparing all model metrics."""
    metric_cols = [c for c in metrics_df.columns if c not in ("training_time",)]
    fig = go.Figure()
    for col in metric_cols:
        fig.add_trace(go.Bar(
            name=col.upper(),
            x=metrics_df.index.tolist(),
            y=metrics_df[col].tolist(),
        ))
    fig.update_layout(
        barmode="group",
        title="Model Performance Comparison",
        yaxis=dict(range=[0, 1.05], title="Score"),
        xaxis_title="Model",
        template="plotly_dark",
        legend_title="Metric",
    )
    return fig


def plotly_sensor_timeline(
    df: pd.DataFrame,
    sensor_cols: Optional[List[str]] = None,
    n_points: int = 500,
) -> go.Figure:
    """Multi-line chart of sensor readings over time (index as x-axis)."""
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    target_like = [c for c in numeric if "failure" in c.lower() or "label" in c.lower()]
    plot_cols = sensor_cols or [c for c in numeric if c not in target_like][:6]

    sample = df[plot_cols].head(n_points)
    fig = go.Figure()
    for i, col in enumerate(sample.columns):
        fig.add_trace(go.Scatter(
            x=list(sample.index),
            y=sample[col].tolist(),
            mode="lines",
            name=col,
            line=dict(color=_PALETTE[i % len(_PALETTE)]),
        ))
    fig.update_layout(
        title="Sensor Readings Over Time",
        xaxis_title="Sample Index",
        yaxis_title="Value",
        template="plotly_dark",
        hovermode="x unified",
        height=400,
    )
    return fig


def plotly_prediction_history(history_df: pd.DataFrame) -> go.Figure:
    """Scatter + bar chart for a session's prediction history."""
    if history_df.empty:
        fig = go.Figure()
        fig.update_layout(title="No predictions yet.", template="plotly_dark")
        return fig

    fig = make_subplots(
        rows=1, cols=2,
        subplot_titles=("Failure Probability Over Predictions", "Risk Level Distribution"),
    )

    # Left: scatter of probabilities
    fig.add_trace(
        go.Scatter(
            x=list(range(1, len(history_df) + 1)),
            y=history_df["failure_probability"].tolist(),
            mode="markers+lines",
            marker=dict(
                color=history_df["failure_probability"].tolist(),
                colorscale="RdYlGn_r",
                size=10,
                showscale=True,
            ),
            name="Failure Probability",
        ),
        row=1, col=1,
    )

    # Right: risk level bar
    risk_counts = history_df["risk_level"].value_counts()
    fig.add_trace(
        go.Bar(
            x=risk_counts.index.tolist(),
            y=risk_counts.values.tolist(),
            marker_color=[_RISK_COLOURS.get(r, "#7f7f7f") for r in risk_counts.index],
            name="Risk Count",
        ),
        row=1, col=2,
    )

    fig.update_layout(template="plotly_dark", height=400, showlegend=False)
    return fig
