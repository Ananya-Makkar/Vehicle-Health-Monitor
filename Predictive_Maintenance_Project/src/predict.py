"""
src/predict.py
--------------
Inference engine for the Predictive Maintenance system.

MaintenancePredictor wraps a trained model and exposes:
  - predict()          — binary prediction
  - predict_proba()    — failure probability
  - predict_batch()    — whole DataFrame at once
  - get_recommendation() — full maintenance report dict
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

import config
from src.logger import get_logger
from src.utils import (
    compute_risk_level,
    estimate_maintenance_cost,
    estimate_rul,
    load_object,
    timer,
)

logger = get_logger(__name__)


class MaintenancePredictor:
    """
    High-level inference interface for the predictive maintenance pipeline.

    Parameters
    ----------
    model_path : Path or str, optional
        Path to a joblib-serialised model. Defaults to the best model path
        defined in ``config.BEST_MODEL_PATH``.
    scaler_path : Path or str, optional
        Path to a joblib-serialised scaler.  Defaults to ``config.SCALER_PATH``.
    encoder_path : Path or str, optional
        Path to a joblib-serialised dict of label encoders.
    """

    def __init__(
        self,
        model_path: Optional[Union[Path, str]] = None,
        scaler_path: Optional[Union[Path, str]] = None,
        encoder_path: Optional[Union[Path, str]] = None,
    ) -> None:
        self._model_path   = Path(model_path   or config.BEST_MODEL_PATH)
        self._scaler_path  = Path(scaler_path  or config.SCALER_PATH)
        self._encoder_path = Path(encoder_path or config.ENCODER_PATH)

        self._model   = None
        self._scaler  = None
        self._encoders: Dict[str, Any] = {}

        self._load_artefacts()

    # ------------------------------------------------------------------ #
    # Artefact loading                                                      #
    # ------------------------------------------------------------------ #

    def _load_artefacts(self) -> None:
        """Load model, scaler, and encoders from disk."""
        if self._model_path.exists():
            self._model = load_object(self._model_path)
            logger.info("Model loaded from %s", self._model_path)
        else:
            logger.warning("Model file not found: %s", self._model_path)

        if self._scaler_path.exists():
            self._scaler = load_object(self._scaler_path)
            logger.info("Scaler loaded from %s", self._scaler_path)

        if self._encoder_path.exists():
            self._encoders = load_object(self._encoder_path)
            logger.info("Encoders loaded from %s", self._encoder_path)

    def is_ready(self) -> bool:
        """Return True when a model has been loaded successfully."""
        return self._model is not None

    # ------------------------------------------------------------------ #
    # Preprocessing helpers                                                 #
    # ------------------------------------------------------------------ #

    def _preprocess_input(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply saved encoders + scaler to a raw input DataFrame."""
        df = df.copy()

        # Encode categoricals
        for col, le in self._encoders.items():
            if col in df.columns:
                known_classes = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda v: v if v in known_classes else le.classes_[0]
                )
                df[col] = le.transform(df[col])

        # Scale numerics
        if self._scaler is not None:
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            try:
                df[numeric_cols] = self._scaler.transform(df[numeric_cols])
            except Exception as exc:
                logger.warning("Scaling failed: %s — continuing without scaling", exc)

        return df

    # ------------------------------------------------------------------ #
    # Core prediction methods                                               #
    # ------------------------------------------------------------------ #

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return binary failure predictions (0 = OK, 1 = Failure).

        Parameters
        ----------
        X : pd.DataFrame
            Raw feature rows (un-scaled, original format).
        """
        self._assert_ready()
        X_proc = self._preprocess_input(X)
        return self._model.predict(X_proc)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """
        Return probability of failure for each row.

        Returns
        -------
        np.ndarray of shape (n_samples,) with values in [0, 1].
        """
        self._assert_ready()
        X_proc = self._preprocess_input(X)

        if hasattr(self._model, "predict_proba"):
            return self._model.predict_proba(X_proc)[:, 1]
        elif hasattr(self._model, "decision_function"):
            scores = self._model.decision_function(X_proc)
            scores = (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
            return scores
        else:
            return self._model.predict(X_proc).astype(float)

    # ------------------------------------------------------------------ #
    # High-level batch prediction                                          #
    # ------------------------------------------------------------------ #

    @timer
    def predict_batch(
        self,
        df: pd.DataFrame,
        include_rul: bool = True,
        include_cost: bool = True,
    ) -> pd.DataFrame:
        """
        Run the full prediction pipeline on a batch of rows.

        Parameters
        ----------
        df : pd.DataFrame
            Raw feature rows (may include non-feature columns).
        include_rul : bool
            Append Remaining Useful Life estimate.
        include_cost : bool
            Append maintenance cost estimation.

        Returns
        -------
        pd.DataFrame
            Original columns plus prediction outputs:
            failure_prediction, failure_probability, risk_level,
            [estimated_rul, expected_failure_cost, preventive_cost, savings]
        """
        self._assert_ready()

        # Keep a copy of raw for reference, process a clean version
        result_df = df.copy()

        probs = self.predict_proba(df)
        preds = (probs >= 0.5).astype(int)

        result_df["failure_prediction"] = preds
        result_df["failure_probability"] = np.round(probs, 4)
        result_df["risk_level"] = [compute_risk_level(p) for p in probs]

        if include_rul:
            result_df["estimated_rul"] = [estimate_rul(p) for p in probs]

        if include_cost:
            costs = [estimate_maintenance_cost(p) for p in probs]
            result_df["expected_failure_cost"] = [c["expected_failure_cost"] for c in costs]
            result_df["preventive_cost"]        = [c["preventive_cost"] for c in costs]
            result_df["savings"]                = [c["savings"] for c in costs]
            result_df["cost_recommendation"]    = [c["recommendation"] for c in costs]

        logger.info(
            "Batch prediction — %d rows | %d predicted failures (%.1f%%)",
            len(df),
            int(preds.sum()),
            preds.mean() * 100,
        )
        return result_df

    # ------------------------------------------------------------------ #
    # Single-row recommendation report                                     #
    # ------------------------------------------------------------------ #

    def get_recommendation(
        self,
        row: Union[pd.DataFrame, pd.Series, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """
        Generate a comprehensive maintenance recommendation for a single vehicle.

        Parameters
        ----------
        row : DataFrame row, Series, or dict of feature values.

        Returns
        -------
        dict with keys:
            failure_prediction, failure_probability, risk_level,
            estimated_rul, maintenance_cost, recommendation_text,
            action_items
        """
        self._assert_ready()

        # Normalise input to a single-row DataFrame
        if isinstance(row, dict):
            df_row = pd.DataFrame([row])
        elif isinstance(row, pd.Series):
            df_row = row.to_frame().T.reset_index(drop=True)
        elif isinstance(row, pd.DataFrame):
            df_row = row.head(1).reset_index(drop=True)
        else:
            raise TypeError(f"Unsupported input type: {type(row)}")

        prob  = float(self.predict_proba(df_row)[0])
        pred  = int(prob >= 0.5)
        risk  = compute_risk_level(prob)
        rul   = estimate_rul(prob)
        costs = estimate_maintenance_cost(prob)

        recommendation_text, action_items = _build_recommendation(risk, rul, costs)

        report = {
            "failure_prediction":    pred,
            "failure_probability":   round(prob, 4),
            "risk_level":            risk,
            "estimated_rul_cycles":  rul,
            "maintenance_cost":      costs,
            "recommendation_text":   recommendation_text,
            "action_items":          action_items,
        }

        logger.info(
            "Recommendation: prob=%.3f | risk=%s | RUL=%.0f cycles",
            prob, risk, rul,
        )
        return report

    # ------------------------------------------------------------------ #
    # Internals                                                             #
    # ------------------------------------------------------------------ #

    def _assert_ready(self) -> None:
        if not self.is_ready():
            raise RuntimeError(
                "No model loaded. Run the training pipeline first or supply a valid model_path."
            )


# ---------------------------------------------------------------------------
# Helper — recommendation engine
# ---------------------------------------------------------------------------

def _build_recommendation(
    risk: str,
    rul: float,
    costs: Dict[str, float],
) -> tuple[str, List[str]]:
    """Map a risk level to human-readable recommendation text and action items."""
    templates = {
        "LOW": (
            "✅ Vehicle is operating normally. Continue standard monitoring schedule.",
            [
                "Maintain regular service intervals.",
                "Log next scheduled inspection.",
                "No immediate action required.",
            ],
        ),
        "MEDIUM": (
            "⚠️ Mild anomaly detected. Schedule preventive inspection within the next operating cycle.",
            [
                "Inspect sensor readings for trend deviations.",
                "Check coolant and lubrication levels.",
                "Schedule workshop appointment within 2 weeks.",
                "Monitor torque and rotational speed more frequently.",
            ],
        ),
        "HIGH": (
            "🔶 Significant degradation detected. Reduce operational load and plan maintenance soon.",
            [
                "Reduce vehicle duty cycle by 30–50%.",
                "Run comprehensive diagnostic scan immediately.",
                "Inspect tool/component wear and thermal management.",
                "Order replacement parts pre-emptively.",
                "Schedule urgent workshop appointment within 72 hours.",
            ],
        ),
        "CRITICAL": (
            "🚨 CRITICAL: Imminent failure risk. Take vehicle offline and perform emergency inspection.",
            [
                "STOP vehicle operations immediately.",
                "Conduct emergency full-system diagnostic.",
                "Inspect all mechanical and thermal subsystems.",
                "Do NOT resume operation until cleared by qualified technician.",
                "Estimated failure within current operational window without intervention.",
            ],
        ),
    }

    text, actions = templates.get(risk, templates["CRITICAL"])

    if costs["savings"] > 0:
        actions.append(
            f"💰 Preventive maintenance saves approximately "
            f"${costs['savings']:,.0f} vs. a breakdown event."
        )

    return text, actions
