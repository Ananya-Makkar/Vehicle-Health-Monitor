"""
app/streamlit_app.py
--------------------
Professional Streamlit dashboard for the Predictive Maintenance system.

Run:
    streamlit run app/streamlit_app.py
"""

import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import streamlit as st

# Make project root importable when running from app/
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import config

# ── Page config (must be first Streamlit call) ────────────────────────────
st.set_page_config(
    page_title="🚗 Predictive Maintenance — AV",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Inject dark-mode CSS override ────────────────────────────────────────
st.markdown(
    """
    <style>
    /* ---- global dark theme overrides ---- */
    body, .stApp { background-color: #0e1117; color: #fafafa; }
    .stSidebar { background-color: #161b22; }
    .block-container { padding-top: 1.5rem; padding-bottom: 2rem; }

    /* metric card */
    [data-testid="metric-container"] {
        background: #1c2128;
        border: 1px solid #30363d;
        border-radius: 10px;
        padding: 0.75rem 1rem;
    }

    /* risk badges */
    .badge-low      { background:#1a4731; color:#2ecc71; padding:4px 12px;
                      border-radius:20px; font-weight:700; font-size:1.1rem; }
    .badge-medium   { background:#422e07; color:#f1c40f; padding:4px 12px;
                      border-radius:20px; font-weight:700; font-size:1.1rem; }
    .badge-high     { background:#461a03; color:#e67e22; padding:4px 12px;
                      border-radius:20px; font-weight:700; font-size:1.1rem; }
    .badge-critical { background:#3b1111; color:#e74c3c; padding:4px 12px;
                      border-radius:20px; font-weight:700; font-size:1.1rem; }

    /* divider */
    .divider { border-top: 1px solid #30363d; margin: 1rem 0; }
    </style>
    """,
    unsafe_allow_html=True,
)

# ── Lazy imports (heavy) ──────────────────────────────────────────────────
@st.cache_resource(show_spinner=False)
def _load_predictor():
    """Load the trained predictor (cached across sessions)."""
    from src.predict import MaintenancePredictor
    try:
        pred = MaintenancePredictor()
        return pred if pred.is_ready() else None
    except Exception:
        return None


@st.cache_resource(show_spinner=False)
def _load_model_metrics() -> Optional[pd.DataFrame]:
    """Load the saved accuracy report CSV."""
    path = config.REPORT_PATHS["accuracy_report"]
    if path.exists():
        return pd.read_csv(path, index_col="model")
    return None


@st.cache_data(show_spinner=False)
def _load_history() -> pd.DataFrame:
    return pd.DataFrame(
        columns=["timestamp", "failure_prediction", "failure_probability",
                 "risk_level", "estimated_rul"]
    )


# ── Shared state ──────────────────────────────────────────────────────────
if "history" not in st.session_state:
    st.session_state["history"] = _load_history().copy()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------

def render_sidebar() -> str:
    with st.sidebar:
        st.image(
            "https://img.icons8.com/color/96/000000/autonomous-car.png",
            width=72,
        )
        st.title("🛠 Nav")
        page = st.radio(
            "Go to",
            [
                "🏠 Home",
                "📊 EDA & Visualisation",
                "🤖 Vehicle Prediction",
                "📋 Batch Prediction",
                "📈 Model Comparison",
                "📜 Prediction History",
            ],
            label_visibility="collapsed",
        )
        st.divider()
        st.caption(
            "**Predictive Maintenance**  \n"
            "Autonomous Vehicle Health Monitor  \n"
            f"Model path: `{config.BEST_MODEL_PATH.name}`"
        )
    return page


# ---------------------------------------------------------------------------
# Page: Home
# ---------------------------------------------------------------------------

def page_home() -> None:
    st.title("🚗 Predictive Maintenance for Autonomous Vehicles")
    st.markdown(
        "> *Real-time vehicle health monitoring powered by machine learning.*"
    )

    predictor = _load_predictor()
    model_ok  = predictor is not None and predictor.is_ready()

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Model Status", "✅ Loaded" if model_ok else "❌ Not loaded")
    col2.metric("Dataset", config.DATASET_NAME.upper())

    metrics_df = _load_model_metrics()
    if metrics_df is not None:
        best_row = metrics_df["f1"].idxmax()
        col3.metric("Best Model", best_row)
        col4.metric("Best F1", f"{metrics_df.loc[best_row, 'f1']:.3f}")
    else:
        col3.metric("Reports", "Not generated")
        col4.metric("Run pipeline", "python main.py")

    st.divider()
    st.markdown(
        """
        ### What this dashboard does

        | Feature | Description |
        |---------|-------------|
        | 🤖 Single Prediction | Enter sensor readings and get an instant health assessment |
        | 📋 Batch Prediction  | Upload a CSV of vehicle data for fleet-level analysis |
        | 📊 EDA               | Explore the training dataset with interactive charts |
        | 📈 Model Comparison  | Compare all trained models side-by-side |
        | 📜 History           | Review all predictions made in this session |

        ### Quick-start
        ```bash
        # Train models first
        python main.py

        # Launch dashboard
        streamlit run app/streamlit_app.py
        ```
        """
    )

    if not model_ok:
        st.warning(
            "⚠️ No trained model found. Run `python main.py` first to train and save models."
        )


# ---------------------------------------------------------------------------
# Page: EDA & Visualisation
# ---------------------------------------------------------------------------

def page_eda() -> None:
    st.title("📊 Exploratory Data Analysis")

    # Load sample dataset
    @st.cache_data(show_spinner="Loading dataset…")
    def _get_raw() -> pd.DataFrame:
        from src.data_loader import DataLoader
        return DataLoader().load()

    df = _get_raw()
    col_cfg = config.COLUMN_CONFIG.get(config.DATASET_NAME, config.COLUMN_CONFIG["custom"])
    target_col = col_cfg["target"]

    # ── Overview ──
    st.subheader("📁 Dataset Overview")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Rows", f"{df.shape[0]:,}")
    c2.metric("Columns", df.shape[1])
    c3.metric("Missing Values", int(df.isnull().sum().sum()))
    c4.metric(
        "Failure Rate",
        f"{df[target_col].mean() * 100:.2f}%" if target_col in df.columns else "N/A",
    )

    with st.expander("🔍 Raw Data Preview"):
        st.dataframe(df.head(100), use_container_width=True)

    with st.expander("📊 Statistical Summary"):
        st.dataframe(df.describe().T, use_container_width=True)

    st.divider()

    # ── Plots ──
    from src.visualization import (
        plotly_sensor_timeline,
        plotly_feature_importance,
    )
    import plotly.express as px

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Class Distribution", "Correlation Matrix", "Sensor Timeline", "Feature Distributions"]
    )

    with tab1:
        if target_col in df.columns:
            counts = df[target_col].value_counts().rename({0: "Normal", 1: "Failure"})
            fig = px.pie(
                values=counts.values,
                names=counts.index.tolist(),
                title="Target Class Distribution",
                color_discrete_sequence=["#2ecc71", "#e74c3c"],
                template="plotly_dark",
                hole=0.4,
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab2:
        numeric = df.select_dtypes(include=[np.number])
        corr = numeric.corr()
        import plotly.graph_objects as go
        fig_corr = go.Figure(go.Heatmap(
            z=corr.values,
            x=corr.columns.tolist(),
            y=corr.columns.tolist(),
            colorscale="RdBu",
            zmid=0,
            text=corr.round(2).values,
            texttemplate="%{text}",
            textfont={"size": 9},
        ))
        fig_corr.update_layout(
            title="Pearson Correlation Matrix",
            template="plotly_dark",
            height=600,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

    with tab3:
        fig_tl = plotly_sensor_timeline(df)
        st.plotly_chart(fig_tl, use_container_width=True)

    with tab4:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        feat = st.selectbox("Select feature", numeric_cols)
        fig_hist = px.histogram(
            df,
            x=feat,
            color=target_col if target_col in df.columns else None,
            barmode="overlay",
            template="plotly_dark",
            title=f"Distribution of {feat}",
            color_discrete_map={0: "#2ecc71", 1: "#e74c3c"},
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Single Vehicle Prediction
# ---------------------------------------------------------------------------

_RISK_BADGE = {
    "LOW":      '<span class="badge-low">🟢 LOW</span>',
    "MEDIUM":   '<span class="badge-medium">🟡 MEDIUM</span>',
    "HIGH":     '<span class="badge-high">🟠 HIGH</span>',
    "CRITICAL": '<span class="badge-critical">🔴 CRITICAL</span>',
}


def page_vehicle_prediction() -> None:
    st.title("🤖 Vehicle Health Prediction")
    st.markdown("Enter sensor readings below to get a real-time maintenance assessment.")

    predictor = _load_predictor()
    if predictor is None or not predictor.is_ready():
        st.error("❌ Model not loaded. Run `python main.py` first.")
        return

    with st.form("prediction_form"):
        st.subheader("Sensor Inputs")
        c1, c2, c3 = st.columns(3)

        product_type  = c1.selectbox("Product Type",   ["L", "M", "H"], index=0)
        air_temp      = c2.number_input("Air Temperature (K)",     value=300.0, step=0.1, format="%.1f")
        proc_temp     = c3.number_input("Process Temperature (K)", value=310.0, step=0.1, format="%.1f")
        rot_speed     = c1.number_input("Rotational Speed (rpm)",  value=1500,  step=10)
        torque        = c2.number_input("Torque (Nm)",             value=40.0,  step=0.5, format="%.1f")
        tool_wear     = c3.number_input("Tool Wear (min)",         value=100,   step=1)

        submitted = st.form_submit_button("🔍 Predict Maintenance Need", use_container_width=True)

    if not submitted:
        return

    input_data = {
        "Type":                       product_type,
        "Air temperature [K]":        air_temp,
        "Process temperature [K]":    proc_temp,
        "Rotational speed [rpm]":     rot_speed,
        "Torque [Nm]":                torque,
        "Tool wear [min]":            tool_wear,
    }

    with st.spinner("Running inference…"):
        try:
            report = predictor.get_recommendation(input_data)
        except Exception as exc:
            st.error(f"Prediction error: {exc}")
            return

    prob  = report["failure_probability"]
    risk  = report["risk_level"]
    rul   = report["estimated_rul_cycles"]
    costs = report["maintenance_cost"]

    # ── Results ──────────────────────────────────────────────────────────
    st.divider()
    st.subheader("🩺 Diagnosis")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Failure Probability", f"{prob * 100:.1f}%")
    col1.markdown(f"**Risk Level:** {_RISK_BADGE.get(risk, risk)}", unsafe_allow_html=True)
    col2.metric("Predicted RUL", f"{rul:.0f} cycles")
    col3.metric("Expected Failure Cost", f"${costs['expected_failure_cost']:,.0f}")
    col4.metric("Preventive Cost", f"${costs['preventive_cost']:,.0f}")

    # Risk gauge
    from src.visualization import plotly_risk_gauge
    st.plotly_chart(plotly_risk_gauge(prob), use_container_width=False)

    # Recommendation
    st.markdown(f"### {report['recommendation_text']}", unsafe_allow_html=True)
    with st.expander("📋 Action Items"):
        for item in report["action_items"]:
            st.markdown(f"- {item}")

    # Savings callout
    if costs["savings"] > 0:
        st.success(
            f"💰 Preventive maintenance saves an estimated **${costs['savings']:,.0f}** "
            "versus an unplanned breakdown."
        )
    else:
        st.info("ℹ️ Current risk is low. Standard monitoring is sufficient.")

    # Save to history
    new_row = {
        "timestamp":           time.strftime("%Y-%m-%d %H:%M:%S"),
        "failure_prediction":  report["failure_prediction"],
        "failure_probability": prob,
        "risk_level":          risk,
        "estimated_rul":       rul,
    }
    st.session_state["history"] = pd.concat(
        [st.session_state["history"], pd.DataFrame([new_row])],
        ignore_index=True,
    )


# ---------------------------------------------------------------------------
# Page: Batch Prediction
# ---------------------------------------------------------------------------

def page_batch_prediction() -> None:
    st.title("📋 Batch Vehicle Fleet Prediction")

    predictor = _load_predictor()
    if predictor is None or not predictor.is_ready():
        st.error("❌ Model not loaded. Run `python main.py` first.")
        return

    st.markdown(
        "Upload a CSV file containing sensor readings for multiple vehicles. "
        "The system will predict failure probability and maintenance requirements for each row."
    )

    uploaded = st.file_uploader(
        "Upload vehicle sensor CSV",
        type=["csv"],
        help="Must contain the same feature columns used during training.",
    )

    if uploaded is None:
        # Offer sample download
        st.info("No file uploaded yet. You can download a sample below.")
        from src.data_loader import DataLoader
        sample = DataLoader()._generate_synthetic_ai4i(n_samples=50)
        target_col = config.COLUMN_CONFIG[config.DATASET_NAME]["target"]
        drop_cols  = config.COLUMN_CONFIG[config.DATASET_NAME]["drop_cols"]
        sample = sample.drop(columns=[c for c in drop_cols + [target_col] if c in sample.columns])
        st.download_button(
            "⬇️ Download Sample CSV",
            data=sample.to_csv(index=False),
            file_name="sample_input.csv",
            mime="text/csv",
        )
        return

    df_raw = pd.read_csv(uploaded)
    st.write(f"**Uploaded:** {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")
    st.dataframe(df_raw.head(5), use_container_width=True)

    if st.button("⚡ Run Batch Prediction", use_container_width=True):
        with st.spinner("Predicting…"):
            try:
                result_df = predictor.predict_batch(df_raw)
            except Exception as exc:
                st.error(f"Batch prediction error: {exc}")
                return

        st.success(f"✅ Predicted {len(result_df)} rows.")

        # Summary metrics
        c1, c2, c3, c4 = st.columns(4)
        n_fail = int(result_df["failure_prediction"].sum())
        c1.metric("Vehicles Predicted",   len(result_df))
        c2.metric("Predicted Failures",   n_fail)
        c3.metric("Failure Rate",         f"{n_fail / len(result_df) * 100:.1f}%")
        c4.metric("Critical Risk Count",
                  int((result_df["risk_level"] == "CRITICAL").sum()))

        # Risk breakdown
        import plotly.express as px
        risk_counts = result_df["risk_level"].value_counts()
        colour_map = {"LOW": "#2ecc71", "MEDIUM": "#f1c40f",
                      "HIGH": "#e67e22", "CRITICAL": "#e74c3c"}
        fig = px.bar(
            x=risk_counts.index,
            y=risk_counts.values,
            title="Risk Level Distribution",
            color=risk_counts.index,
            color_discrete_map=colour_map,
            template="plotly_dark",
        )
        st.plotly_chart(fig, use_container_width=True)

        # Full results table
        st.dataframe(result_df, use_container_width=True)

        # Download
        csv_bytes = result_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "⬇️ Download Prediction Results CSV",
            data=csv_bytes,
            file_name="prediction_results.csv",
            mime="text/csv",
        )


# ---------------------------------------------------------------------------
# Page: Model Comparison
# ---------------------------------------------------------------------------

def page_model_comparison() -> None:
    st.title("📈 Model Comparison & Evaluation")

    metrics_df = _load_model_metrics()
    if metrics_df is None:
        st.warning("No model evaluation report found. Run `python main.py` first.")
        return

    st.subheader("Performance Metrics")
    st.dataframe(
        metrics_df.style.highlight_max(
            subset=["accuracy", "precision", "recall", "f1", "roc_auc"],
            color="#1a4731",
        ).format("{:.4f}", subset=["accuracy", "precision", "recall", "f1", "roc_auc"]),
        use_container_width=True,
    )

    from src.visualization import plotly_model_comparison
    fig = plotly_model_comparison(metrics_df[["accuracy", "precision", "recall", "f1", "roc_auc"]])
    st.plotly_chart(fig, use_container_width=True)

    # Static report images
    st.divider()
    st.subheader("📊 Report Charts")
    img_cols = st.columns(2)
    for i, (label, key) in enumerate([
        ("Confusion Matrix",   "confusion_matrix"),
        ("ROC Curve",          "roc_curve"),
        ("Feature Importance", "feature_importance"),
    ]):
        path = config.REPORT_PATHS.get(key)
        if path and Path(path).exists():
            with img_cols[i % 2]:
                st.image(str(path), caption=label, use_container_width=True)

    # CV details
    st.divider()
    if "cv_mean_f1" in metrics_df.columns:
        st.subheader("🔄 Cross-Validation Summary")
        cv_df = metrics_df[["cv_mean_f1", "cv_std_f1"]].rename(
            columns={"cv_mean_f1": "Mean F1", "cv_std_f1": "Std F1"}
        )
        st.dataframe(cv_df.style.format("{:.4f}"), use_container_width=True)


# ---------------------------------------------------------------------------
# Page: Prediction History
# ---------------------------------------------------------------------------

def page_history() -> None:
    st.title("📜 Prediction History")

    history = st.session_state.get("history", pd.DataFrame())

    if history.empty:
        st.info("No predictions made in this session yet. Go to **Vehicle Prediction** to start.")
        return

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Predictions", len(history))
    c2.metric("Failures Detected", int(history["failure_prediction"].sum()))
    c3.metric("Avg Failure Prob", f"{history['failure_probability'].mean() * 100:.1f}%")
    c4.metric("Avg RUL", f"{history['estimated_rul'].mean():.0f} cycles")

    from src.visualization import plotly_prediction_history
    fig = plotly_prediction_history(history)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(history, use_container_width=True)

    csv = history.to_csv(index=False).encode("utf-8")
    st.download_button(
        "⬇️ Export History CSV",
        data=csv,
        file_name="prediction_history.csv",
        mime="text/csv",
    )

    if st.button("🗑️ Clear History"):
        st.session_state["history"] = _load_history().copy()
        st.rerun()


# ---------------------------------------------------------------------------
# Router
# ---------------------------------------------------------------------------

def main() -> None:
    page = render_sidebar()

    if "Home" in page:
        page_home()
    elif "EDA" in page:
        page_eda()
    elif "Vehicle Prediction" in page:
        page_vehicle_prediction()
    elif "Batch" in page:
        page_batch_prediction()
    elif "Model Comparison" in page:
        page_model_comparison()
    elif "History" in page:
        page_history()


if __name__ == "__main__":
    main()
