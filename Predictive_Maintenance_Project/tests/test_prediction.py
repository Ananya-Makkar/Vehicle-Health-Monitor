"""
tests/test_prediction.py
------------------------
Unit tests for src/predict.py — MaintenancePredictor and helper utilities.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import MaintenancePredictor, _build_recommendation
from src.utils import (
    compute_risk_level,
    estimate_maintenance_cost,
    estimate_rul,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def trained_rf(tmp_path) -> tuple:
    """Train a tiny Random Forest, save it, return (model, path)."""
    X_arr, y_arr = make_classification(
        n_samples=300, n_features=6, n_informative=4, random_state=0
    )
    model = RandomForestClassifier(n_estimators=10, random_state=0)
    model.fit(X_arr, y_arr)

    import joblib
    model_path = tmp_path / "test_model.pkl"
    joblib.dump(model, model_path)
    return model, model_path, X_arr, y_arr


@pytest.fixture
def predictor(trained_rf, tmp_path) -> MaintenancePredictor:
    """MaintenancePredictor loaded with a saved RF model (no scaler/encoder)."""
    model, model_path, _, _ = trained_rf
    # Create dummy scaler and encoder paths that don't exist → predictor skips them
    return MaintenancePredictor(
        model_path=model_path,
        scaler_path=tmp_path / "nonexistent_scaler.pkl",
        encoder_path=tmp_path / "nonexistent_encoder.pkl",
    )


@pytest.fixture
def feature_df() -> pd.DataFrame:
    """Six-column feature DataFrame matching trained_rf layout."""
    rng = np.random.default_rng(42)
    return pd.DataFrame(rng.normal(size=(10, 6)), columns=[f"f{i}" for i in range(6)])


# ---------------------------------------------------------------------------
# Tests: compute_risk_level
# ---------------------------------------------------------------------------

class TestComputeRiskLevel:
    @pytest.mark.parametrize("prob,expected", [
        (0.00, "LOW"),
        (0.10, "LOW"),
        (0.24, "LOW"),
        (0.25, "MEDIUM"),
        (0.49, "MEDIUM"),
        (0.50, "HIGH"),
        (0.74, "HIGH"),
        (0.75, "CRITICAL"),
        (1.00, "CRITICAL"),
    ])
    def test_correct_level(self, prob, expected):
        assert compute_risk_level(prob) == expected

    def test_returns_string(self):
        assert isinstance(compute_risk_level(0.5), str)


# ---------------------------------------------------------------------------
# Tests: estimate_rul
# ---------------------------------------------------------------------------

class TestEstimateRul:
    def test_zero_prob_returns_max(self):
        """0% failure → maximum RUL."""
        rul = estimate_rul(0.0, max_cycles=500)
        assert rul == 500.0

    def test_high_prob_returns_low_rul(self):
        rul = estimate_rul(0.99, max_cycles=500)
        assert rul < 10.0

    def test_non_negative(self):
        for p in [0.0, 0.5, 0.99, 1.0]:
            assert estimate_rul(p) >= 0.0

    def test_monotone_decreasing(self):
        probs = [0.0, 0.25, 0.5, 0.75, 1.0]
        ruls = [estimate_rul(p) for p in probs]
        assert ruls == sorted(ruls, reverse=True)


# ---------------------------------------------------------------------------
# Tests: estimate_maintenance_cost
# ---------------------------------------------------------------------------

class TestEstimateMaintenanceCost:
    def test_returns_required_keys(self):
        result = estimate_maintenance_cost(0.5)
        for key in ("expected_failure_cost", "preventive_cost", "savings", "recommendation"):
            assert key in result

    def test_high_prob_saves_money(self):
        """High failure probability → preventive is cheaper → positive savings."""
        result = estimate_maintenance_cost(0.99)
        assert result["savings"] > 0

    def test_low_prob_no_savings(self):
        """Very low failure probability → preventive not worth it."""
        result = estimate_maintenance_cost(0.01)
        assert result["savings"] < 0

    def test_expected_cost_scales_with_prob(self):
        cost_25 = estimate_maintenance_cost(0.25)["expected_failure_cost"]
        cost_75 = estimate_maintenance_cost(0.75)["expected_failure_cost"]
        assert cost_75 > cost_25

    def test_custom_costs(self):
        result = estimate_maintenance_cost(0.5, cost_failure=10_000, cost_preventive=1_000)
        assert result["expected_failure_cost"] == pytest.approx(5_000.0, abs=1.0)


# ---------------------------------------------------------------------------
# Tests: MaintenancePredictor.is_ready
# ---------------------------------------------------------------------------

class TestPredictorIsReady:
    def test_ready_with_loaded_model(self, predictor):
        assert predictor.is_ready()

    def test_not_ready_without_model(self, tmp_path):
        p = MaintenancePredictor(
            model_path=tmp_path / "no_model.pkl",
            scaler_path=tmp_path / "no_scaler.pkl",
            encoder_path=tmp_path / "no_encoder.pkl",
        )
        assert not p.is_ready()


# ---------------------------------------------------------------------------
# Tests: predict
# ---------------------------------------------------------------------------

class TestPredictorPredict:
    def test_predict_returns_array(self, predictor, feature_df):
        result = predictor.predict(feature_df)
        assert isinstance(result, np.ndarray)
        assert len(result) == len(feature_df)

    def test_predict_binary_values(self, predictor, feature_df):
        result = predictor.predict(feature_df)
        assert set(result).issubset({0, 1})

    def test_predict_raises_when_not_ready(self, tmp_path, feature_df):
        p = MaintenancePredictor(
            model_path=tmp_path / "none.pkl",
            scaler_path=tmp_path / "none.pkl",
            encoder_path=tmp_path / "none.pkl",
        )
        with pytest.raises(RuntimeError):
            p.predict(feature_df)


# ---------------------------------------------------------------------------
# Tests: predict_proba
# ---------------------------------------------------------------------------

class TestPredictorPredictProba:
    def test_returns_array_in_0_1(self, predictor, feature_df):
        proba = predictor.predict_proba(feature_df)
        assert isinstance(proba, np.ndarray)
        assert proba.min() >= 0.0
        assert proba.max() <= 1.0

    def test_length_matches_input(self, predictor, feature_df):
        proba = predictor.predict_proba(feature_df)
        assert len(proba) == len(feature_df)


# ---------------------------------------------------------------------------
# Tests: predict_batch
# ---------------------------------------------------------------------------

class TestPredictorPredictBatch:
    def test_returns_dataframe(self, predictor, feature_df):
        result = predictor.predict_batch(feature_df)
        assert isinstance(result, pd.DataFrame)

    def test_has_required_columns(self, predictor, feature_df):
        result = predictor.predict_batch(feature_df)
        for col in ("failure_prediction", "failure_probability", "risk_level"):
            assert col in result.columns

    def test_rul_column_present(self, predictor, feature_df):
        result = predictor.predict_batch(feature_df, include_rul=True)
        assert "estimated_rul" in result.columns

    def test_cost_columns_present(self, predictor, feature_df):
        result = predictor.predict_batch(feature_df, include_cost=True)
        assert "expected_failure_cost" in result.columns
        assert "preventive_cost" in result.columns

    def test_probabilities_in_range(self, predictor, feature_df):
        result = predictor.predict_batch(feature_df)
        assert result["failure_probability"].between(0.0, 1.0).all()

    def test_risk_levels_valid(self, predictor, feature_df):
        valid = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
        result = predictor.predict_batch(feature_df)
        assert set(result["risk_level"].unique()).issubset(valid)


# ---------------------------------------------------------------------------
# Tests: get_recommendation
# ---------------------------------------------------------------------------

class TestPredictorGetRecommendation:
    def test_returns_dict(self, predictor, feature_df):
        result = predictor.get_recommendation(feature_df.iloc[0])
        assert isinstance(result, dict)

    def test_has_all_required_keys(self, predictor, feature_df):
        result = predictor.get_recommendation(feature_df.iloc[0])
        for key in ("failure_prediction", "failure_probability", "risk_level",
                    "estimated_rul_cycles", "maintenance_cost",
                    "recommendation_text", "action_items"):
            assert key in result, f"Missing key: {key}"

    def test_accepts_dict_input(self, predictor, feature_df):
        row_dict = feature_df.iloc[0].to_dict()
        result = predictor.get_recommendation(row_dict)
        assert "risk_level" in result

    def test_accepts_series_input(self, predictor, feature_df):
        result = predictor.get_recommendation(feature_df.iloc[0])
        assert "risk_level" in result

    def test_probability_in_0_1(self, predictor, feature_df):
        result = predictor.get_recommendation(feature_df.iloc[0])
        assert 0.0 <= result["failure_probability"] <= 1.0

    def test_action_items_is_list(self, predictor, feature_df):
        result = predictor.get_recommendation(feature_df.iloc[0])
        assert isinstance(result["action_items"], list)
        assert len(result["action_items"]) > 0


# ---------------------------------------------------------------------------
# Tests: _build_recommendation
# ---------------------------------------------------------------------------

class TestBuildRecommendation:
    @pytest.mark.parametrize("risk", ["LOW", "MEDIUM", "HIGH", "CRITICAL"])
    def test_returns_text_and_list(self, risk):
        costs = {"expected_failure_cost": 5000, "preventive_cost": 2500,
                 "savings": 2500, "recommendation": "PREVENTIVE"}
        text, actions = _build_recommendation(risk, rul=100.0, costs=costs)
        assert isinstance(text, str)
        assert len(text) > 0
        assert isinstance(actions, list)
        assert len(actions) > 0

    def test_critical_includes_stop_keyword(self):
        costs = {"expected_failure_cost": 15000, "preventive_cost": 2500,
                 "savings": 12500, "recommendation": "PREVENTIVE"}
        text, _ = _build_recommendation("CRITICAL", rul=5.0, costs=costs)
        assert any(kw in text.upper() for kw in ("CRITICAL", "STOP", "EMERGENCY"))

    def test_savings_mention_in_actions(self):
        costs = {"expected_failure_cost": 15000, "preventive_cost": 2500,
                 "savings": 12500, "recommendation": "PREVENTIVE"}
        _, actions = _build_recommendation("HIGH", rul=50.0, costs=costs)
        combined = " ".join(actions)
        assert "$" in combined or "saving" in combined.lower()
