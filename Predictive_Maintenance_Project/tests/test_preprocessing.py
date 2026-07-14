"""
tests/test_preprocessing.py
---------------------------
Unit tests for src/preprocessing.py
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).parent.parent.resolve()
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.preprocessing import (
    cap_outliers,
    drop_columns,
    encode_categoricals,
    handle_missing_values,
    remove_duplicates,
    scale_features,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def sample_df() -> pd.DataFrame:
    """Small representative DataFrame matching the AI4I schema."""
    rng = np.random.default_rng(0)
    n = 200
    return pd.DataFrame(
        {
            "Type":                       rng.choice(["L", "M", "H"], n),
            "Air temperature [K]":        rng.normal(300, 2, n),
            "Process temperature [K]":    rng.normal(310, 1.5, n),
            "Rotational speed [rpm]":     rng.integers(1300, 1700, n).astype(float),
            "Torque [Nm]":                rng.normal(40, 10, n),
            "Tool wear [min]":            rng.integers(0, 250, n).astype(float),
            "Machine failure":            rng.integers(0, 2, n),
        }
    )


@pytest.fixture
def df_with_nulls(sample_df: pd.DataFrame) -> pd.DataFrame:
    df = sample_df.copy()
    # Inject 10 NaNs into two columns
    df.loc[df.sample(10, random_state=1).index, "Torque [Nm]"] = np.nan
    df.loc[df.sample(10, random_state=2).index, "Tool wear [min]"] = np.nan
    return df


@pytest.fixture
def df_with_duplicates(sample_df: pd.DataFrame) -> pd.DataFrame:
    df = sample_df.copy()
    duplicates = df.iloc[:15].copy()
    return pd.concat([df, duplicates], ignore_index=True)


@pytest.fixture
def df_with_outliers(sample_df: pd.DataFrame) -> pd.DataFrame:
    df = sample_df.copy()
    # Inject obvious outliers
    df.loc[0, "Torque [Nm]"] = 9999.0
    df.loc[1, "Rotational speed [rpm]"] = -500.0
    return df


# ---------------------------------------------------------------------------
# Tests: drop_columns
# ---------------------------------------------------------------------------

class TestDropColumns:
    def test_drops_existing_columns(self, sample_df):
        result = drop_columns(sample_df, ["Type", "Machine failure"])
        assert "Type" not in result.columns
        assert "Machine failure" not in result.columns

    def test_ignores_missing_columns(self, sample_df):
        # Should not raise even when column is absent
        result = drop_columns(sample_df, ["nonexistent_col"])
        assert result.shape == sample_df.shape

    def test_empty_drop_list(self, sample_df):
        result = drop_columns(sample_df, [])
        assert result.equals(sample_df)

    def test_returns_dataframe(self, sample_df):
        result = drop_columns(sample_df, ["Type"])
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Tests: remove_duplicates
# ---------------------------------------------------------------------------

class TestRemoveDuplicates:
    def test_removes_duplicate_rows(self, df_with_duplicates, sample_df):
        result = remove_duplicates(df_with_duplicates)
        # Should end up with at most the original row count
        assert len(result) <= len(sample_df)

    def test_no_duplicates_unchanged(self, sample_df):
        result = remove_duplicates(sample_df)
        assert len(result) == len(sample_df)

    def test_returns_dataframe(self, df_with_duplicates):
        result = remove_duplicates(df_with_duplicates)
        assert isinstance(result, pd.DataFrame)


# ---------------------------------------------------------------------------
# Tests: handle_missing_values
# ---------------------------------------------------------------------------

class TestHandleMissingValues:
    def test_median_strategy(self, df_with_nulls):
        result = handle_missing_values(df_with_nulls, strategy="median")
        assert result.isnull().sum().sum() == 0

    def test_mean_strategy(self, df_with_nulls):
        result = handle_missing_values(df_with_nulls, strategy="mean")
        assert result.isnull().sum().sum() == 0

    def test_constant_strategy(self, df_with_nulls):
        result = handle_missing_values(df_with_nulls, strategy="constant", fill_value=-1.0)
        assert result.isnull().sum().sum() == 0
        # Filled values should be -1
        mask = df_with_nulls["Torque [Nm]"].isnull()
        assert (result.loc[mask, "Torque [Nm]"] == -1.0).all()

    def test_drop_strategy(self, df_with_nulls):
        result = handle_missing_values(df_with_nulls, strategy="drop")
        assert result.isnull().sum().sum() == 0
        assert len(result) < len(df_with_nulls)

    def test_no_nulls_unchanged_shape(self, sample_df):
        result = handle_missing_values(sample_df)
        assert result.shape == sample_df.shape


# ---------------------------------------------------------------------------
# Tests: encode_categoricals
# ---------------------------------------------------------------------------

class TestEncodeCategoricals:
    def test_encodes_column(self, sample_df):
        result, encoders = encode_categoricals(sample_df, ["Type"])
        assert result["Type"].dtype in [np.int32, np.int64, int]

    def test_returns_encoders_dict(self, sample_df):
        _, encoders = encode_categoricals(sample_df, ["Type"])
        assert "Type" in encoders
        assert hasattr(encoders["Type"], "classes_")

    def test_skips_missing_columns(self, sample_df):
        result, encoders = encode_categoricals(sample_df, ["nonexistent"])
        assert "nonexistent" not in encoders

    def test_multiple_categoricals(self, sample_df):
        df = sample_df.copy()
        df["status"] = np.random.choice(["ok", "warn"], len(df))
        result, encoders = encode_categoricals(df, ["Type", "status"])
        assert "Type" in encoders and "status" in encoders


# ---------------------------------------------------------------------------
# Tests: cap_outliers
# ---------------------------------------------------------------------------

class TestCapOutliers:
    def test_iqr_capping(self, df_with_outliers):
        before_max = df_with_outliers["Torque [Nm]"].max()
        result = cap_outliers(df_with_outliers.select_dtypes(include=[np.number]),
                              method="iqr")
        after_max = result["Torque [Nm]"].max()
        assert after_max < before_max, "Outlier should have been capped"

    def test_zscore_capping(self, df_with_outliers):
        before_val = df_with_outliers.loc[0, "Torque [Nm]"]
        result = cap_outliers(df_with_outliers.select_dtypes(include=[np.number]),
                              method="zscore")
        after_val = result.loc[0, "Torque [Nm]"]
        assert after_val < before_val

    def test_no_nulls_after_capping(self, df_with_outliers):
        result = cap_outliers(df_with_outliers, method="iqr")
        assert result.isnull().sum().sum() == 0

    def test_shape_unchanged(self, df_with_outliers):
        result = cap_outliers(df_with_outliers, method="iqr")
        assert result.shape == df_with_outliers.shape


# ---------------------------------------------------------------------------
# Tests: scale_features
# ---------------------------------------------------------------------------

class TestScaleFeatures:
    @pytest.fixture
    def split_data(self, sample_df):
        from sklearn.model_selection import train_test_split
        X = sample_df.drop(columns=["Type", "Machine failure"])
        X_train, X_test = train_test_split(X, test_size=0.2, random_state=42)
        return X_train, X_test

    def test_standard_scaler(self, split_data):
        X_train, X_test = split_data
        X_tr_sc, X_te_sc, scaler = scale_features(X_train, X_test, scaler_type="standard")
        # Training set should have near-zero mean and near-unit variance
        means = X_tr_sc.mean(axis=0)
        assert np.allclose(means, 0, atol=1e-6), "Scaled training mean should be ~0"

    def test_minmax_scaler(self, split_data):
        X_train, X_test = split_data
        X_tr_sc, _, _ = scale_features(X_train, X_test, scaler_type="minmax")
        assert X_tr_sc.min().min() >= 0.0
        assert X_tr_sc.max().max() <= 1.0 + 1e-9

    def test_robust_scaler(self, split_data):
        X_train, X_test = split_data
        X_tr_sc, X_te_sc, scaler = scale_features(X_train, X_test, scaler_type="robust")
        assert X_tr_sc.shape == X_train.shape
        assert X_te_sc.shape == X_test.shape

    def test_shapes_preserved(self, split_data):
        X_train, X_test = split_data
        X_tr_sc, X_te_sc, _ = scale_features(X_train, X_test)
        assert X_tr_sc.shape == X_train.shape
        assert X_te_sc.shape == X_test.shape

    def test_scaler_returned(self, split_data):
        X_train, X_test = split_data
        _, _, scaler = scale_features(X_train, X_test)
        assert hasattr(scaler, "transform")


# ---------------------------------------------------------------------------
# Integration test: full pipeline
# ---------------------------------------------------------------------------

class TestPreprocessPipeline:
    def test_pipeline_output_types(self, sample_df):
        from src.preprocessing import preprocess_pipeline
        import config
        # Patch config so it doesn't save artefacts during testing
        X_train, X_test, y_train, y_test, scaler = preprocess_pipeline(
            sample_df,
            dataset_name="ai4i2020",
            save_scaler=False,
            save_encoders=False,
        )
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(X_test, pd.DataFrame)
        assert isinstance(y_train, pd.Series)
        assert isinstance(y_test, pd.Series)
        assert hasattr(scaler, "transform")

    def test_no_target_in_features(self, sample_df):
        from src.preprocessing import preprocess_pipeline
        X_train, X_test, y_train, y_test, _ = preprocess_pipeline(
            sample_df, dataset_name="ai4i2020", save_scaler=False, save_encoders=False,
        )
        assert "Machine failure" not in X_train.columns
        assert "Machine failure" not in X_test.columns

    def test_no_nulls_in_output(self, sample_df):
        from src.preprocessing import preprocess_pipeline
        X_train, X_test, y_train, y_test, _ = preprocess_pipeline(
            sample_df, dataset_name="ai4i2020", save_scaler=False, save_encoders=False,
        )
        assert X_train.isnull().sum().sum() == 0
        assert X_test.isnull().sum().sum() == 0
