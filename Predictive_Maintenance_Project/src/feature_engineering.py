"""
src/feature_engineering.py
--------------------------
Domain-specific feature engineering for predictive maintenance:
  - Rolling statistics (mean, std, max) over sensor windows
  - Interaction features between correlated sensors
  - Power / torque derived features
  - Cumulative wear indicator
  - Temperature differential
  - Vibration proxy
"""

from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

import config
from src.logger import get_logger
from src.utils import timer

logger = get_logger(__name__)


# ---------------------------------------------------------------------------
# Individual feature constructors
# ---------------------------------------------------------------------------

def add_temperature_differential(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the difference between process temperature and air temperature.
    A rising differential can signal abnormal heat build-up.
    """
    air_col  = next((c for c in df.columns if "Air temperature"  in c), None)
    proc_col = next((c for c in df.columns if "Process temperature" in c), None)

    if air_col and proc_col:
        df["temp_differential"] = df[proc_col] - df[air_col]
        logger.debug("Added 'temp_differential'")
    return df


def add_power_feature(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mechanical power proxy:  Power ≈ (2π × RPM × Torque) / 60.
    Deviations from expected power indicate mechanical issues.
    """
    rpm_col    = next((c for c in df.columns if "Rotational speed" in c), None)
    torque_col = next((c for c in df.columns if "Torque" in c), None)

    if rpm_col and torque_col:
        df["power_kw"] = (2 * np.pi * df[rpm_col] * df[torque_col]) / 60_000
        logger.debug("Added 'power_kw'")
    return df


def add_wear_rate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute tool wear normalised by rotational speed as a wear-rate proxy.
    High tool wear at low speed → tool degradation.
    """
    wear_col = next((c for c in df.columns if "Tool wear" in c), None)
    rpm_col  = next((c for c in df.columns if "Rotational speed" in c), None)

    if wear_col and rpm_col:
        df["wear_rate"] = df[wear_col] / (df[rpm_col].replace(0, np.nan).fillna(1))
        logger.debug("Added 'wear_rate'")
    return df


def add_torque_per_rpm(df: pd.DataFrame) -> pd.DataFrame:
    """Torque-to-RPM ratio — correlates with bearing load."""
    rpm_col    = next((c for c in df.columns if "Rotational speed" in c), None)
    torque_col = next((c for c in df.columns if "Torque" in c), None)

    if rpm_col and torque_col:
        df["torque_per_rpm"] = df[torque_col] / (df[rpm_col].replace(0, np.nan).fillna(1))
        logger.debug("Added 'torque_per_rpm'")
    return df


def add_heat_dissipation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Heat dissipation failure proxy:
      HDF ≈ (Air_temp - Process_temp) × RPM
    Lower RPM cannot compensate for high process temperatures.
    """
    air_col  = next((c for c in df.columns if "Air temperature"     in c), None)
    proc_col = next((c for c in df.columns if "Process temperature" in c), None)
    rpm_col  = next((c for c in df.columns if "Rotational speed"    in c), None)

    if air_col and proc_col and rpm_col:
        df["heat_dissipation"] = (df[air_col] - df[proc_col]) * df[rpm_col]
        logger.debug("Added 'heat_dissipation'")
    return df


def add_rolling_statistics(
    df: pd.DataFrame,
    cols: Optional[List[str]] = None,
    window: int = 5,
) -> pd.DataFrame:
    """
    Add rolling mean and rolling standard deviation for selected numeric columns.
    Useful when the DataFrame represents time-ordered sensor readings per unit.
    """
    numeric = df.select_dtypes(include=[np.number]).columns.tolist()
    target_col_name = "Machine failure"   # exclude from rolling
    cols_to_roll = cols or [c for c in numeric if c != target_col_name][:6]

    for col in cols_to_roll:
        if col in df.columns:
            df[f"{col}_roll_mean_{window}"] = (
                df[col].rolling(window, min_periods=1).mean()
            )
            df[f"{col}_roll_std_{window}"] = (
                df[col].rolling(window, min_periods=1).std().fillna(0)
            )
    logger.debug("Added rolling statistics (window=%d) for %d columns", window, len(cols_to_roll))
    return df


def add_polynomial_interactions(
    df: pd.DataFrame,
    col_pairs: Optional[List[Tuple[str, str]]] = None,
) -> pd.DataFrame:
    """
    Create pairwise interaction features (col_a × col_b) for specified pairs.
    Automatically tries common sensor combinations if no pairs supplied.
    """
    auto_pairs = [
        ("Rotational speed [rpm]", "Torque [Nm]"),
        ("Air temperature [K]", "Process temperature [K]"),
        ("Tool wear [min]", "Torque [Nm]"),
    ]
    pairs = col_pairs or auto_pairs

    for col_a, col_b in pairs:
        if col_a in df.columns and col_b in df.columns:
            safe_a = col_a.split("[")[0].strip().replace(" ", "_").lower()
            safe_b = col_b.split("[")[0].strip().replace(" ", "_").lower()
            feat_name = f"interact_{safe_a}_x_{safe_b}"
            df[feat_name] = df[col_a] * df[col_b]
            logger.debug("Added interaction feature '%s'", feat_name)
    return df


def add_cumulative_wear(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute cumulative sum of tool wear when data is sequentially ordered.
    Represents total tool exposure to that point.
    """
    wear_col = next((c for c in df.columns if "Tool wear" in c), None)
    if wear_col:
        df["cumulative_wear"] = df[wear_col].cumsum()
        logger.debug("Added 'cumulative_wear'")
    return df


def add_vibration_proxy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Approximate vibration as the absolute deviation of RPM from its rolling mean.
    High vibration correlates with bearing wear.
    """
    rpm_col = next((c for c in df.columns if "Rotational speed" in c), None)
    if rpm_col:
        rolling_mean = df[rpm_col].rolling(5, min_periods=1).mean()
        df["vibration_proxy"] = (df[rpm_col] - rolling_mean).abs()
        logger.debug("Added 'vibration_proxy'")
    return df


# ---------------------------------------------------------------------------
# Master feature engineering function
# ---------------------------------------------------------------------------

@timer
def engineer_features(
    df: pd.DataFrame,
    add_rolling: bool = False,
    add_interactions: bool = True,
) -> pd.DataFrame:
    """
    Apply all domain-specific feature engineering steps to a DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Preprocessed feature DataFrame (numeric, no nulls).
    add_rolling : bool
        Whether to add rolling statistics (requires sequential data).
    add_interactions : bool
        Whether to add pairwise interaction features.

    Returns
    -------
    pd.DataFrame
        DataFrame with additional engineered features appended.
    """
    original_cols = df.shape[1]
    logger.info("=== Feature Engineering START — %d input features ===", original_cols)

    df = add_temperature_differential(df)
    df = add_power_feature(df)
    df = add_wear_rate(df)
    df = add_torque_per_rpm(df)
    df = add_heat_dissipation(df)
    df = add_vibration_proxy(df)
    df = add_cumulative_wear(df)

    if add_interactions:
        df = add_polynomial_interactions(df)

    if add_rolling:
        df = add_rolling_statistics(df)

    # Drop any columns that became all-NaN (e.g. std of a constant)
    all_nan = df.columns[df.isnull().all()].tolist()
    if all_nan:
        df = df.drop(columns=all_nan)
        logger.warning("Dropped all-NaN engineered columns: %s", all_nan)

    # Fill remaining NaNs (can appear in std-derived features for small windows)
    df = df.fillna(0)

    added = df.shape[1] - original_cols
    logger.info("=== Feature Engineering END — added %d feature(s), total %d ===", added, df.shape[1])
    return df
