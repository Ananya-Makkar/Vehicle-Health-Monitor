"""
src/preprocessing.py
--------------------
End-to-end preprocessing pipeline:
  1. Drop irrelevant columns
  2. Remove duplicates
  3. Handle missing values
  4. Encode categorical columns
  5. Detect & cap outliers
  6. Scale numeric features
  7. Train/test split
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import (
    LabelEncoder,
    MinMaxScaler,
    RobustScaler,
    StandardScaler,
)

import config
from src.logger import get_logger
from src.utils import save_object, timer

logger = get_logger(__name__)

ScalerType = StandardScaler | MinMaxScaler | RobustScaler


# ---------------------------------------------------------------------------
# Individual preprocessing steps
# ---------------------------------------------------------------------------

def drop_columns(df: pd.DataFrame, cols_to_drop: List[str]) -> pd.DataFrame:
    """Remove columns that are not needed for modelling."""
    existing = [c for c in cols_to_drop if c in df.columns]
    if existing:
        df = df.drop(columns=existing)
        logger.info("Dropped columns: %s", existing)
    return df


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """Drop fully-duplicated rows."""
    before = len(df)
    df = df.drop_duplicates()
    removed = before - len(df)
    logger.info("Removed %d duplicate rows", removed)
    return df


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "median",
    fill_value: float = 0.0,
) -> pd.DataFrame:
    """
    Impute or drop missing values.

    Parameters
    ----------
    df : pd.DataFrame
    strategy : str
        'mean' | 'median' | 'mode' | 'drop' | 'constant'
    fill_value : float
        Used when strategy == 'constant'.
    """
    n_missing = df.isnull().sum().sum()
    if n_missing == 0:
        logger.info("No missing values found.")
        return df

    logger.info("Handling %d missing values with strategy='%s'", n_missing, strategy)

    if strategy == "drop":
        df = df.dropna()
    else:
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(include=["object", "category"]).columns.tolist()

        for col in numeric_cols:
            if df[col].isnull().any():
                if strategy == "mean":
                    df[col] = df[col].fillna(df[col].mean())
                elif strategy == "mode":
                    df[col] = df[col].fillna(df[col].mode()[0])
                elif strategy == "constant":
                    df[col] = df[col].fillna(fill_value)
                else:  # default: median
                    df[col] = df[col].fillna(df[col].median())

        for col in cat_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown")

    logger.info("Missing-value handling complete — remaining nulls: %d", df.isnull().sum().sum())
    return df


def encode_categoricals(
    df: pd.DataFrame,
    categorical_cols: List[str],
    encoder_save_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, Dict[str, LabelEncoder]]:
    """
    Label-encode categorical columns and optionally persist the encoders.

    Returns
    -------
    df : pd.DataFrame
        DataFrame with encoded columns.
    encoders : dict
        Mapping ``{column_name: fitted LabelEncoder}``.
    """
    encoders: Dict[str, LabelEncoder] = {}
    existing = [c for c in categorical_cols if c in df.columns]

    for col in existing:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))
        encoders[col] = le
        logger.debug("Encoded '%s' → classes: %s", col, le.classes_.tolist())

    if encoder_save_path and encoders:
        save_object(encoders, encoder_save_path)
        logger.info("Encoders saved → %s", encoder_save_path)

    logger.info("Encoded %d categorical column(s): %s", len(existing), existing)
    return df, encoders


def detect_outliers_iqr(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    iqr_multiplier: float = config.IQR_MULTIPLIER,
) -> pd.DataFrame:
    """Return a boolean mask DataFrame — True where an outlier is detected (IQR method)."""
    cols = numeric_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    mask = pd.DataFrame(False, index=df.index, columns=cols)
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        mask[col] = (df[col] < q1 - iqr_multiplier * iqr) | (df[col] > q3 + iqr_multiplier * iqr)
    return mask


def detect_outliers_zscore(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    threshold: float = config.OUTLIER_THRESHOLD,
) -> pd.DataFrame:
    """Return a boolean mask DataFrame — True where |z-score| > threshold."""
    cols = numeric_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    z_scores = (df[cols] - df[cols].mean()) / df[cols].std(ddof=0)
    return z_scores.abs() > threshold


def cap_outliers(
    df: pd.DataFrame,
    numeric_cols: Optional[List[str]] = None,
    method: str = config.OUTLIER_METHOD,
) -> pd.DataFrame:
    """
    Cap outliers at whisker boundaries (Winsorisation) rather than removing rows.

    Parameters
    ----------
    df : pd.DataFrame
    numeric_cols : list of str, optional
        Columns to inspect; defaults to all numeric.
    method : str
        'iqr' or 'zscore'.
    """
    cols = numeric_cols or df.select_dtypes(include=[np.number]).columns.tolist()
    total_capped = 0

    for col in cols:
        if col not in df.columns:
            continue
        if method == "iqr":
            q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
            iqr = q3 - q1
            lo, hi = q1 - config.IQR_MULTIPLIER * iqr, q3 + config.IQR_MULTIPLIER * iqr
        else:  # zscore
            mean, std = df[col].mean(), df[col].std(ddof=0)
            lo = mean - config.OUTLIER_THRESHOLD * std
            hi = mean + config.OUTLIER_THRESHOLD * std

        n_capped = int(((df[col] < lo) | (df[col] > hi)).sum())
        df[col] = df[col].clip(lower=lo, upper=hi)
        total_capped += n_capped

    logger.info("Capped %d outlier observations using method='%s'", total_capped, method)
    return df


def scale_features(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    scaler_type: str = config.SCALER_TYPE,
    scaler_save_path: Optional[Path] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame, ScalerType]:
    """
    Fit a scaler on training data and transform both train and test sets.

    Parameters
    ----------
    X_train, X_test : pd.DataFrame
    scaler_type : str
        'standard' | 'minmax' | 'robust'
    scaler_save_path : Path, optional
        If provided, persists the fitted scaler to disk.

    Returns
    -------
    X_train_scaled, X_test_scaled : pd.DataFrame
    scaler : fitted scaler object
    """
    scaler_map: Dict[str, ScalerType] = {
        "standard": StandardScaler(),
        "minmax": MinMaxScaler(),
        "robust": RobustScaler(),
    }
    scaler = scaler_map.get(scaler_type, StandardScaler())

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()

    X_train_scaled[numeric_cols] = scaler.fit_transform(X_train[numeric_cols])
    X_test_scaled[numeric_cols] = scaler.transform(X_test[numeric_cols])

    if scaler_save_path:
        save_object(scaler, scaler_save_path)
        logger.info("Scaler saved → %s", scaler_save_path)

    logger.info(
        "Scaled %d numeric feature(s) using %s",
        len(numeric_cols),
        scaler.__class__.__name__,
    )
    return X_train_scaled, X_test_scaled, scaler


# ---------------------------------------------------------------------------
# Master pipeline
# ---------------------------------------------------------------------------

@timer
def preprocess_pipeline(
    df: pd.DataFrame,
    dataset_name: str = config.DATASET_NAME,
    save_scaler: bool = True,
    save_encoders: bool = True,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, ScalerType]:
    """
    Run the full preprocessing pipeline on a raw DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Raw dataset as returned by ``DataLoader.load()``.
    dataset_name : str
        Key in ``config.COLUMN_CONFIG`` to look up column settings.
    save_scaler : bool
        Persist the fitted scaler to ``config.SCALER_PATH``.
    save_encoders : bool
        Persist the fitted label encoders to ``config.ENCODER_PATH``.

    Returns
    -------
    X_train, X_test : pd.DataFrame
    y_train, y_test : pd.Series
    scaler : fitted scaler
    """
    col_cfg = config.COLUMN_CONFIG.get(dataset_name, config.COLUMN_CONFIG["custom"])
    target_col: str = col_cfg["target"]
    drop_cols: List[str] = col_cfg.get("drop_cols", [])
    cat_cols: List[str] = col_cfg.get("categorical_cols", [])

    logger.info("=== Preprocessing Pipeline START ===")
    logger.info("Dataset: %s | Target: '%s'", dataset_name, target_col)

    # 1. Drop irrelevant columns
    df = drop_columns(df, drop_cols)

    # 2. Remove duplicates
    df = remove_duplicates(df)

    # 3. Handle missing values
    df = handle_missing_values(df, strategy="median")

    # 4. Encode categoricals
    encoder_path = config.ENCODER_PATH if save_encoders else None
    df, _ = encode_categoricals(df, cat_cols, encoder_save_path=encoder_path)

    # 5. Separate features and target before outlier capping
    if target_col not in df.columns:
        raise KeyError(
            f"Target column '{target_col}' not found. "
            f"Available columns: {list(df.columns)}"
        )
    y = df[target_col].astype(int)
    X = df.drop(columns=[target_col])

    # 6. Cap outliers on feature columns only
    numeric_feature_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    X = cap_outliers(X, numeric_cols=numeric_feature_cols, method=config.OUTLIER_METHOD)

    # 7. Train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=config.TEST_SIZE,
        random_state=config.RANDOM_STATE,
        stratify=y,
    )
    logger.info(
        "Train/test split — train: %d | test: %d | positive class: %.2f%%",
        len(X_train), len(X_test), y_train.mean() * 100,
    )

    # 8. Scale
    scaler_path = config.SCALER_PATH if save_scaler else None
    X_train, X_test, scaler = scale_features(
        X_train, X_test,
        scaler_type=config.SCALER_TYPE,
        scaler_save_path=scaler_path,
    )

    # Persist processed splits for reproducibility
    _save_processed(X_train, X_test, y_train, y_test)

    logger.info("=== Preprocessing Pipeline END ===")
    return X_train, X_test, y_train, y_test, scaler


def _save_processed(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> None:
    """Save processed splits to ``data/processed/``."""
    out_dir = config.PROCESSED_DATA_DIR
    train_df = X_train.copy()
    train_df[y_train.name or "target"] = y_train.values
    test_df = X_test.copy()
    test_df[y_test.name or "target"] = y_test.values

    train_df.to_csv(out_dir / "train.csv", index=False)
    test_df.to_csv(out_dir / "test.csv", index=False)
    logger.info("Processed splits saved → %s", out_dir)
