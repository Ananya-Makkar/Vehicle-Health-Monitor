"""
src/utils.py
------------
General-purpose utility helpers used across the project.
"""

import time
import json
import hashlib
import functools
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, TypeVar

import numpy as np
import pandas as pd
import joblib

from src.logger import get_logger

logger = get_logger(__name__)

F = TypeVar("F", bound=Callable[..., Any])


# ---------------------------------------------------------------------------
# Decorators
# ---------------------------------------------------------------------------

def timer(func: F) -> F:
    """Decorator that logs the wall-clock execution time of a function."""
    @functools.wraps(func)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = time.perf_counter() - start
        logger.info("⏱  %s completed in %.3f s", func.__qualname__, elapsed)
        return result
    return wrapper  # type: ignore[return-value]


def retry(max_attempts: int = 3, delay: float = 1.0, exceptions: Tuple = (Exception,)):
    """Retry decorator with exponential back-off."""
    def decorator(func: F) -> F:
        @functools.wraps(func)
        def wrapper(*args: Any, **kwargs: Any) -> Any:
            for attempt in range(1, max_attempts + 1):
                try:
                    return func(*args, **kwargs)
                except exceptions as exc:
                    if attempt == max_attempts:
                        raise
                    wait = delay * (2 ** (attempt - 1))
                    logger.warning(
                        "Attempt %d/%d failed for %s: %s — retrying in %.1f s",
                        attempt, max_attempts, func.__qualname__, exc, wait,
                    )
                    time.sleep(wait)
        return wrapper  # type: ignore[return-value]
    return decorator


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------

def save_object(obj: Any, path: Path) -> None:
    """Persist any Python object to disk with joblib."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(obj, path)
    logger.info("Saved object → %s", path)


def load_object(path: Path) -> Any:
    """Load a joblib-serialised object from disk."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Artefact not found: {path}")
    obj = joblib.load(path)
    logger.info("Loaded object ← %s", path)
    return obj


def save_json(data: Dict[str, Any], path: Path) -> None:
    """Save a dict as a pretty-printed JSON file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=2, default=str)
    logger.info("JSON saved → %s", path)


def load_json(path: Path) -> Dict[str, Any]:
    """Load a JSON file into a dict."""
    path = Path(path)
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# DataFrame helpers
# ---------------------------------------------------------------------------

def dataframe_summary(df: pd.DataFrame) -> Dict[str, Any]:
    """Return a concise statistical summary of a DataFrame."""
    return {
        "shape": df.shape,
        "dtypes": df.dtypes.astype(str).to_dict(),
        "null_counts": df.isnull().sum().to_dict(),
        "null_pct": (df.isnull().mean() * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_stats": df.describe().round(4).to_dict(),
    }


def check_class_balance(y: pd.Series) -> pd.DataFrame:
    """Return class-count and class-frequency for a target series."""
    counts = y.value_counts()
    freq = y.value_counts(normalize=True).mul(100).round(2)
    return pd.DataFrame({"count": counts, "pct": freq})


def split_features_target(
    df: pd.DataFrame, target_col: str
) -> Tuple[pd.DataFrame, pd.Series]:
    """Split a DataFrame into feature matrix X and target vector y."""
    if target_col not in df.columns:
        raise KeyError(f"Target column '{target_col}' not found in DataFrame.")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return X, y


# ---------------------------------------------------------------------------
# Risk & RUL helpers
# ---------------------------------------------------------------------------

def compute_risk_level(prob_failure: float) -> str:
    """
    Map a failure probability to a human-readable risk level.

    Parameters
    ----------
    prob_failure : float
        Predicted probability of failure (0–1).

    Returns
    -------
    str
        One of 'LOW', 'MEDIUM', 'HIGH', 'CRITICAL'.
    """
    import config
    for level, (lo, hi) in config.RISK_THRESHOLDS.items():
        if lo <= prob_failure < hi:
            return level
    return "CRITICAL"


def estimate_rul(
    prob_failure: float,
    max_cycles: int = 500,
    alpha: Optional[float] = None,
) -> float:
    """
    Estimate Remaining Useful Life (RUL) from failure probability.

    Uses exponential decay:  RUL = max_cycles * (1 - prob)^alpha

    Parameters
    ----------
    prob_failure : float
        Probability of failure.
    max_cycles : int
        Maximum expected operational cycles (default 500).
    alpha : float, optional
        Decay exponent (default taken from config.RUL_ALPHA).

    Returns
    -------
    float
        Estimated remaining useful life in cycles.
    """
    import config
    _alpha = alpha if alpha is not None else config.RUL_ALPHA
    rul = max_cycles * ((1.0 - float(prob_failure)) ** _alpha)
    return max(0.0, round(rul, 1))


def estimate_maintenance_cost(
    prob_failure: float,
    cost_failure: Optional[float] = None,
    cost_preventive: Optional[float] = None,
) -> Dict[str, float]:
    """
    Compare the expected cost of failure vs. preventive maintenance.

    Returns a dict with 'expected_failure_cost', 'preventive_cost', and
    'savings' (positive → preventive is cheaper).
    """
    import config
    _cf = cost_failure if cost_failure is not None else config.MAINTENANCE_COST_PER_FAILURE
    _cp = cost_preventive if cost_preventive is not None else config.MAINTENANCE_COST_PREVENTIVE

    expected_failure = prob_failure * _cf
    savings = expected_failure - _cp
    return {
        "expected_failure_cost": round(expected_failure, 2),
        "preventive_cost": round(_cp, 2),
        "savings": round(savings, 2),
        "recommendation": "PREVENTIVE" if savings > 0 else "MONITOR",
    }


# ---------------------------------------------------------------------------
# Misc
# ---------------------------------------------------------------------------

def file_hash(path: Path, algorithm: str = "md5") -> str:
    """Compute the hex digest of a file."""
    h = hashlib.new(algorithm)
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def flatten_dict(d: Dict[str, Any], parent_key: str = "", sep: str = ".") -> Dict[str, Any]:
    """Recursively flatten a nested dictionary."""
    items: List[Tuple[str, Any]] = []
    for k, v in d.items():
        new_key = f"{parent_key}{sep}{k}" if parent_key else k
        if isinstance(v, dict):
            items.extend(flatten_dict(v, new_key, sep).items())
        else:
            items.append((new_key, v))
    return dict(items)


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility."""
    import random
    random.seed(seed)
    np.random.seed(seed)
    logger.debug("Random seed set to %d", seed)
