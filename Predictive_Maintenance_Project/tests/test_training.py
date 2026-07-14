"""
tests/test_training.py
----------------------
Unit tests for src/train.py
"""

import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification

PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.train import (
    build_model,
    cross_validate_model,
    select_best_model,
    train_model,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def binary_dataset():
    """Synthetic balanced binary classification dataset."""
    X_arr, y_arr = make_classification(
        n_samples=400,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        random_state=42,
    )
    X = pd.DataFrame(X_arr, columns=[f"f{i}" for i in range(X_arr.shape[1])])
    y = pd.Series(y_arr, name="target")
    return X, y


@pytest.fixture
def split_dataset(binary_dataset):
    X, y = binary_dataset
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)


# ---------------------------------------------------------------------------
# Tests: build_model
# ---------------------------------------------------------------------------

class TestBuildModel:
    @pytest.mark.parametrize("name", [
        "logistic_regression",
        "decision_tree",
        "random_forest",
    ])
    def test_builds_known_models(self, name):
        model = build_model(name)
        assert hasattr(model, "fit"), f"{name} must have fit()"
        assert hasattr(model, "predict"), f"{name} must have predict()"

    def test_raises_on_unknown_model(self):
        with pytest.raises(ValueError, match="Unknown model"):
            build_model("gradient_boost_magic")

    def test_logistic_regression_params(self):
        import config
        model = build_model("logistic_regression")
        assert model.max_iter == config.MODEL_PARAMS["logistic_regression"]["max_iter"]

    def test_random_forest_n_estimators(self):
        import config
        model = build_model("random_forest")
        assert model.n_estimators == config.MODEL_PARAMS["random_forest"]["n_estimators"]


# ---------------------------------------------------------------------------
# Tests: train_model
# ---------------------------------------------------------------------------

class TestTrainModel:
    @pytest.mark.parametrize("name", [
        "logistic_regression",
        "decision_tree",
        "random_forest",
    ])
    def test_trains_and_returns_model(self, name, binary_dataset):
        X, y = binary_dataset
        model, t = train_model(name, X, y, tune_hyperparams=False)
        assert hasattr(model, "predict")
        assert t >= 0.0

    def test_returns_positive_training_time(self, binary_dataset):
        X, y = binary_dataset
        _, t = train_model("logistic_regression", X, y)
        assert t >= 0.0

    def test_model_can_predict(self, binary_dataset):
        X, y = binary_dataset
        model, _ = train_model("decision_tree", X, y)
        preds = model.predict(X)
        assert len(preds) == len(X)
        assert set(preds).issubset({0, 1})

    def test_model_can_predict_proba(self, binary_dataset):
        X, y = binary_dataset
        model, _ = train_model("random_forest", X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (len(X), 2)
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)


# ---------------------------------------------------------------------------
# Tests: cross_validate_model
# ---------------------------------------------------------------------------

class TestCrossValidateModel:
    @pytest.mark.parametrize("name", ["logistic_regression", "random_forest"])
    def test_returns_valid_cv_dict(self, name, binary_dataset):
        X, y = binary_dataset
        result = cross_validate_model(name, X, y, scoring="f1")
        assert "mean"  in result
        assert "std"   in result
        assert "scores" in result
        assert 0.0 <= result["mean"] <= 1.0

    def test_cv_scores_length(self, binary_dataset):
        X, y = binary_dataset
        import config
        result = cross_validate_model("decision_tree", X, y)
        assert len(result["scores"]) == config.CROSS_VAL_FOLDS

    def test_std_is_non_negative(self, binary_dataset):
        X, y = binary_dataset
        result = cross_validate_model("logistic_regression", X, y)
        assert result["std"] >= 0.0


# ---------------------------------------------------------------------------
# Tests: select_best_model
# ---------------------------------------------------------------------------

class TestSelectBestModel:
    @pytest.fixture
    def trained_results(self, binary_dataset) -> Dict[str, Any]:
        X, y = binary_dataset
        results = {}
        for name in ["logistic_regression", "decision_tree", "random_forest"]:
            model, t = train_model(name, X, y)
            results[name] = {"model": model, "training_time": t}
        return results

    def test_returns_best_name_and_model(self, trained_results, split_dataset):
        X_train, X_test, y_train, y_test = split_dataset
        best_name, best_model, best_score = select_best_model(
            trained_results, X_test, y_test, metric="f1", save_best=False
        )
        assert best_name in trained_results
        assert best_model is not None
        assert 0.0 <= best_score <= 1.0

    def test_best_model_is_the_highest_scorer(self, trained_results, split_dataset):
        from sklearn.metrics import f1_score
        X_train, X_test, y_train, y_test = split_dataset
        best_name, _, best_score = select_best_model(
            trained_results, X_test, y_test, metric="f1", save_best=False
        )
        for name, entry in trained_results.items():
            preds = entry["model"].predict(X_test)
            score = f1_score(y_test, preds, zero_division=0)
            assert score <= best_score + 1e-9, (
                f"{name} (f1={score:.4f}) should not beat best ({best_score:.4f})"
            )

    def test_roc_auc_metric(self, trained_results, split_dataset):
        X_train, X_test, y_train, y_test = split_dataset
        best_name, _, best_score = select_best_model(
            trained_results, X_test, y_test, metric="roc_auc", save_best=False
        )
        assert 0.0 <= best_score <= 1.0


# ---------------------------------------------------------------------------
# Integration: train_all_models
# ---------------------------------------------------------------------------

class TestTrainAllModels:
    def test_trains_multiple_models(self, binary_dataset):
        from src.train import train_all_models
        X, y = binary_dataset
        results = train_all_models(X, y, save_models=False, run_cv=False)
        assert len(results) >= 2  # at least LR and DT

    def test_all_results_have_model_key(self, binary_dataset):
        from src.train import train_all_models
        X, y = binary_dataset
        results = train_all_models(X, y, save_models=False, run_cv=False)
        for name, entry in results.items():
            assert "model" in entry, f"Missing 'model' key for {name}"

    def test_cv_included_when_requested(self, binary_dataset):
        from src.train import train_all_models
        X, y = binary_dataset
        results = train_all_models(X, y, save_models=False, run_cv=True)
        for name, entry in results.items():
            assert "cv" in entry, f"Missing 'cv' key for {name}"
            assert "mean" in entry["cv"]

    def test_no_save_when_disabled(self, binary_dataset, tmp_path, monkeypatch):
        """When save_models=False, no .pkl files should appear in models/."""
        import config
        monkeypatch.setattr(config, "MODELS_DIR", tmp_path)
        from src.train import train_all_models
        X, y = binary_dataset
        train_all_models(X, y, save_models=False, run_cv=False)
        pkl_files = list(tmp_path.glob("*.pkl"))
        assert len(pkl_files) == 0
