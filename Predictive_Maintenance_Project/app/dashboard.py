"""
app/dashboard.py
----------------
Standalone dashboard helper utilities for the Streamlit app.
Provides reusable components, layout builders, and chart helpers
that keep streamlit_app.py clean.
"""

from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

# ---------------------------------------------------------------------------
# Metric card grid
# ---------------------------------------------------------------------------

def render_kpi_row(
    metrics: Dict[str, Any],
    icons: Optional[Dict[str, str]] = None,
) -> None:
    """
    Render a single row of Streamlit metric cards.

    Parameters
    ----------
    metrics : dict  ``{label: value}``
    icons   : dict  ``{label: emoji}``  (optional prefix)
    """
    cols = st.columns(len(metrics))
    for col, (label, value) in zip(cols, metrics.items()):
        prefix = (icons or {}).get(label, "")
        display = f"{prefix} {value}" if prefix else str(value)
        col.metric(label=label, value=display)


# ---------------------------------------------------------------------------
# Risk badge HTML
# ---------------------------------------------------------------------------

_BADGE_CSS = {
    "LOW":      ("1a4731", "2ecc71"),
    "MEDIUM":   ("422e07", "f1c40f"),
    "HIGH":     ("461a03", "e67e22"),
    "CRITICAL": ("3b1111", "e74c3c"),
}

_RISK_EMOJI = {
    "LOW":      "🟢",
    "MEDIUM":   "🟡",
    "HIGH":     "🟠",
    "CRITICAL": "🔴",
}


def risk_badge_html(risk: str) -> str:
    """Return an HTML <span> styled as a coloured risk badge."""
    bg, fg = _BADGE_CSS.get(risk, ("333", "fff"))
    emoji = _RISK_EMOJI.get(risk, "⚪")
    return (
        f'<span style="background:#{bg};color:#{fg};padding:4px 14px;'
        f'border-radius:20px;font-weight:700;font-size:1rem;">'
        f'{emoji} {risk}</span>'
    )


def render_risk_summary_table(result_df: pd.DataFrame) -> None:
    """
    Display a summary of risk-level breakdown from a batch prediction DataFrame.

    Parameters
    ----------
    result_df : pd.DataFrame
        Must contain 'risk_level' column.
    """
    if "risk_level" not in result_df.columns:
        st.warning("No risk_level column found.")
        return

    summary = result_df["risk_level"].value_counts().rename("Count")
    summary_df = summary.to_frame().reset_index()
    summary_df.columns = ["Risk Level", "Count"]
    summary_df["% of Fleet"] = (summary_df["Count"] / len(result_df) * 100).round(1)
    summary_df["Badge"] = summary_df["Risk Level"].apply(risk_badge_html)

    st.markdown("#### Risk Level Breakdown")
    # Display with HTML badges
    for _, row in summary_df.iterrows():
        c1, c2, c3 = st.columns([2, 1, 1])
        c1.markdown(row["Badge"], unsafe_allow_html=True)
        c2.markdown(f"**{row['Count']}** vehicles")
        c3.markdown(f"**{row['% of Fleet']}%**")


# ---------------------------------------------------------------------------
# Sensor health cards
# ---------------------------------------------------------------------------

def render_sensor_health_cards(
    row: Dict[str, Any],
    thresholds: Optional[Dict[str, Tuple[float, float]]] = None,
) -> None:
    """
    Display sensor readings as colour-coded health cards.

    Parameters
    ----------
    row : dict  ``{sensor_name: value}``
    thresholds : dict  ``{sensor: (warn_threshold, critical_threshold)}``
    """
    default_thresholds = {
        "Air temperature [K]":        (305.0, 310.0),
        "Process temperature [K]":    (314.0, 318.0),
        "Rotational speed [rpm]":     (1800.0, 2000.0),
        "Torque [Nm]":                (60.0, 75.0),
        "Tool wear [min]":            (180.0, 220.0),
    }
    _thresholds = thresholds or default_thresholds

    cols = st.columns(len(row))
    for col, (sensor, value) in zip(cols, row.items()):
        warn, crit = _thresholds.get(sensor, (float("inf"), float("inf")))
        try:
            val_f = float(value)
            colour = "green" if val_f < warn else ("orange" if val_f < crit else "red")
            status = "✅" if val_f < warn else ("⚠️" if val_f < crit else "🔴")
        except (ValueError, TypeError):
            colour = "gray"
            status = "ℹ️"

        short_name = sensor.split("[")[0].strip()
        unit = (sensor.split("[")[1].rstrip("]") if "[" in sensor else "")
        col.metric(
            label=f"{status} {short_name}",
            value=f"{value} {unit}",
        )


# ---------------------------------------------------------------------------
# Model leaderboard
# ---------------------------------------------------------------------------

def render_model_leaderboard(metrics_df: pd.DataFrame) -> None:
    """
    Render a colour-coded leaderboard table of model metrics.

    Parameters
    ----------
    metrics_df : pd.DataFrame
        Index = model names; columns = metric names.
    """
    cols_to_show = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc"]
                    if c in metrics_df.columns]

    if not cols_to_show:
        st.warning("No metric columns found.")
        return

    styled = (
        metrics_df[cols_to_show]
        .style.highlight_max(color="#1a4731")
        .highlight_min(color="#3b1111")
        .format("{:.4f}")
        .set_table_styles([{
            "selector": "th",
            "props": [("font-weight", "bold"), ("background-color", "#161b22")],
        }])
    )
    st.dataframe(styled, use_container_width=True)

    # Trophy for best model
    best_model = metrics_df["f1"].idxmax() if "f1" in metrics_df.columns else None
    if best_model:
        st.success(f"🏆 Best model by F1: **{best_model}** "
                   f"(F1 = {metrics_df.loc[best_model, 'f1']:.4f})")


# ---------------------------------------------------------------------------
# Plotly helpers
# ---------------------------------------------------------------------------

def plotly_failure_probability_scatter(
    result_df: pd.DataFrame,
    id_col: Optional[str] = None,
) -> go.Figure:
    """
    Scatter plot of failure probabilities per vehicle, coloured by risk level.

    Parameters
    ----------
    result_df : pd.DataFrame
        Must contain 'failure_probability' and 'risk_level'.
    id_col : str, optional
        Column to use as x-axis labels (defaults to row index).
    """
    risk_colour = {"LOW": "#2ecc71", "MEDIUM": "#f1c40f",
                   "HIGH": "#e67e22", "CRITICAL": "#e74c3c"}

    x_vals = (
        result_df[id_col].tolist()
        if id_col and id_col in result_df.columns
        else list(range(len(result_df)))
    )

    fig = go.Figure()
    for risk, colour in risk_colour.items():
        mask = result_df["risk_level"] == risk
        if mask.any():
            fig.add_trace(go.Scatter(
                x=[x for x, m in zip(x_vals, mask) if m],
                y=result_df.loc[mask, "failure_probability"].tolist(),
                mode="markers",
                marker=dict(color=colour, size=10, opacity=0.85),
                name=risk,
            ))

    fig.add_hline(y=0.5, line_dash="dash", line_color="white", opacity=0.4,
                  annotation_text="Decision Threshold (0.5)")

    fig.update_layout(
        title="Failure Probability per Vehicle",
        xaxis_title="Vehicle ID / Index",
        yaxis_title="Failure Probability",
        yaxis=dict(range=[0, 1]),
        template="plotly_dark",
        legend_title="Risk Level",
        height=450,
    )
    return fig


def plotly_rul_distribution(result_df: pd.DataFrame) -> go.Figure:
    """Histogram of estimated RUL across fleet."""
    if "estimated_rul" not in result_df.columns:
        fig = go.Figure()
        fig.update_layout(title="No RUL data available.", template="plotly_dark")
        return fig

    fig = px.histogram(
        result_df,
        x="estimated_rul",
        nbins=30,
        color="risk_level" if "risk_level" in result_df.columns else None,
        color_discrete_map={"LOW": "#2ecc71", "MEDIUM": "#f1c40f",
                            "HIGH": "#e67e22", "CRITICAL": "#e74c3c"},
        title="Estimated RUL Distribution",
        labels={"estimated_rul": "Remaining Useful Life (cycles)"},
        template="plotly_dark",
    )
    return fig


def plotly_cost_savings_waterfall(costs: Dict[str, float]) -> go.Figure:
    """Waterfall chart showing cost breakdown."""
    fig = go.Figure(go.Waterfall(
        name="Cost Analysis",
        orientation="v",
        measure=["absolute", "relative", "total"],
        x=["Expected Failure Cost", "Preventive Savings", "Net Cost"],
        textposition="outside",
        y=[
            costs.get("expected_failure_cost", 0),
            -costs.get("savings", 0),
            costs.get("preventive_cost", 0),
        ],
        connector={"line": {"color": "rgba(63,63,63,0.5)"}},
        decreasing={"marker": {"color": "#2ecc71"}},
        increasing={"marker": {"color": "#e74c3c"}},
        totals={"marker": {"color": "#3498db"}},
    ))
    fig.update_layout(
        title="Maintenance Cost Analysis",
        yaxis_title="Cost (USD)",
        template="plotly_dark",
        height=400,
    )
    return fig


# ---------------------------------------------------------------------------
# Section header utility
# ---------------------------------------------------------------------------

def section_header(title: str, subtitle: str = "") -> None:
    """Render a styled section header."""
    st.markdown(f"## {title}")
    if subtitle:
        st.markdown(f"*{subtitle}*")
    st.markdown('<hr class="divider">', unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Footer
# ---------------------------------------------------------------------------

def render_footer() -> None:
    """Render a styled footer at the bottom of a page."""
    st.divider()
    st.markdown(
        """
        <div style="text-align:center;color:#666;font-size:0.85rem;padding:1rem 0;">
        🚗 Predictive Maintenance for Autonomous Vehicles &nbsp;|&nbsp;
        Built with Streamlit, Scikit-learn, XGBoost &amp; Plotly &nbsp;|&nbsp;
        <a href="https://github.com" style="color:#58a6ff;">GitHub</a>
        </div>
        """,
        unsafe_allow_html=True,
    )
