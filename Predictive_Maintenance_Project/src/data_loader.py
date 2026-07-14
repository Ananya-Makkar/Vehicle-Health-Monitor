"""
src/data_loader.py
------------------
Responsible for loading raw data from multiple sources and returning a
clean, unified DataFrame ready for preprocessing.

Supported datasets
------------------
- AI4I 2020 Predictive Maintenance  (UCI / Kaggle)
- NASA CMAPSS Turbofan Engine Degradation
- Azure Predictive Maintenance
- Any generic CSV with a user-specified target column
"""

import io
from pathlib import Path
from typing import Optional, Union
from urllib.request import urlopen, Request
from urllib.error import URLError

import numpy as np
import pandas as pd

import config
from src.logger import get_logger
from src.utils import timer

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Public dataset URLs (fallback if local file absent)
# ---------------------------------------------------------------------------
DATASET_URLS = {
    "ai4i2020": (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00601/ai4i2020.csv"
    ),
}


class DataLoader:
    """
    Unified data-loading façade.

    Parameters
    ----------
    dataset_name : str
        Key from ``config.DATASET_NAME`` or ``config.COLUMN_CONFIG``.
    custom_path : Path or str, optional
        Path to a user-supplied CSV file (overrides ``dataset_name``).
    """

    def __init__(
        self,
        dataset_name: str = config.DATASET_NAME,
        custom_path: Optional[Union[Path, str]] = None,
    ) -> None:
        self.dataset_name = dataset_name
        self.custom_path = Path(custom_path) if custom_path else None
        self._raw_df: Optional[pd.DataFrame] = None

    # ------------------------------------------------------------------ #
    # Public API                                                            #
    # ------------------------------------------------------------------ #

    @timer
    def load(self) -> pd.DataFrame:
        """
        Load and return the raw dataset.

        Tries local files first, then remote URLs, then synthetic fallback.

        Returns
        -------
        pd.DataFrame
            Raw, unprocessed dataset.
        """
        if self.custom_path:
            df = self._load_csv(self.custom_path)
        elif self.dataset_name == "ai4i2020":
            df = self._load_ai4i2020()
        elif self.dataset_name == "nasa_cmapss":
            df = self._load_nasa_cmapss()
        elif self.dataset_name == "azure":
            df = self._load_azure()
        else:
            df = self._load_generic()

        self._raw_df = df
        logger.info(
            "Dataset loaded — shape: %s | columns: %s",
            df.shape,
            list(df.columns),
        )
        return df

    @property
    def raw_df(self) -> pd.DataFrame:
        """Cached raw DataFrame (available after ``load()``)."""
        if self._raw_df is None:
            raise RuntimeError("Call load() before accessing raw_df.")
        return self._raw_df

    # ------------------------------------------------------------------ #
    # Dataset-specific loaders                                              #
    # ------------------------------------------------------------------ #

    def _load_ai4i2020(self) -> pd.DataFrame:
        """Load the AI4I 2020 Predictive Maintenance dataset."""
        local = config.SAMPLE_DATASET_PATH
        if local.exists():
            logger.info("Loading AI4I 2020 from local path: %s", local)
            return self._load_csv(local)

        raw_dir_file = config.RAW_DATA_DIR / "ai4i2020.csv"
        if raw_dir_file.exists():
            logger.info("Loading AI4I 2020 from raw dir: %s", raw_dir_file)
            return self._load_csv(raw_dir_file)

        # Try remote download
        url = DATASET_URLS.get("ai4i2020", "")
        if url:
            try:
                logger.info("Attempting remote download from %s", url)
                df = self._download_csv(url)
                df.to_csv(raw_dir_file, index=False)
                return df
            except (URLError, Exception) as exc:
                logger.warning("Remote download failed: %s — using synthetic data", exc)

        logger.info("Generating synthetic AI4I 2020 data")
        return self._generate_synthetic_ai4i()

    def _load_nasa_cmapss(self) -> pd.DataFrame:
        """Load NASA CMAPSS turbofan dataset (expects local file)."""
        possible = [
            config.RAW_DATA_DIR / "train_FD001.txt",
            config.RAW_DATA_DIR / "CMAPSSData.csv",
            config.SAMPLE_DATASET_PATH,
        ]
        for p in possible:
            if p.exists():
                logger.info("Loading NASA CMAPSS from %s", p)
                if p.suffix == ".txt":
                    return self._load_cmapss_txt(p)
                return self._load_csv(p)

        logger.warning("NASA CMAPSS file not found — generating synthetic data")
        return self._generate_synthetic_cmapss()

    def _load_azure(self) -> pd.DataFrame:
        """Load Azure Predictive Maintenance dataset (expects local CSV)."""
        candidates = [
            config.RAW_DATA_DIR / "PdM_telemetry.csv",
            config.RAW_DATA_DIR / "azure_pm.csv",
            config.SAMPLE_DATASET_PATH,
        ]
        for p in candidates:
            if p.exists():
                logger.info("Loading Azure PM dataset from %s", p)
                return self._load_csv(p)

        logger.warning("Azure PM file not found — generating synthetic data")
        return self._generate_synthetic_ai4i()   # re-use similar schema

    def _load_generic(self) -> pd.DataFrame:
        """Load any CSV from the sample_dataset path or raw dir."""
        if config.SAMPLE_DATASET_PATH.exists():
            return self._load_csv(config.SAMPLE_DATASET_PATH)
        # Look for any CSV in raw/
        csvs = list(config.RAW_DATA_DIR.glob("*.csv"))
        if csvs:
            logger.info("Loading generic CSV: %s", csvs[0])
            return self._load_csv(csvs[0])
        logger.warning("No CSV found — generating synthetic data")
        return self._generate_synthetic_ai4i()

    # ------------------------------------------------------------------ #
    # IO helpers                                                            #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _load_csv(path: Path) -> pd.DataFrame:
        try:
            df = pd.read_csv(path, encoding="utf-8")
        except UnicodeDecodeError:
            df = pd.read_csv(path, encoding="latin-1")
        logger.debug("Read %d rows × %d cols from %s", *df.shape, path)
        return df

    @staticmethod
    def _load_cmapss_txt(path: Path) -> pd.DataFrame:
        """Parse CMAPSS space-separated text files."""
        cols = (
            ["unit", "cycle"]
            + [f"os_{i}" for i in range(1, 4)]
            + [f"s_{i}" for i in range(1, 22)]
        )
        df = pd.read_csv(path, sep=r"\s+", header=None, names=cols)
        # Create binary failure label: failure in last `threshold` cycles
        threshold = 30
        max_cycles = df.groupby("unit")["cycle"].max().rename("max_cycle")
        df = df.join(max_cycles, on="unit")
        df["label"] = (df["max_cycle"] - df["cycle"] <= threshold).astype(int)
        df.drop(columns=["max_cycle"], inplace=True)
        return df

    @staticmethod
    def _download_csv(url: str) -> pd.DataFrame:
        req = Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urlopen(req, timeout=30) as resp:
            content = resp.read().decode("utf-8")
        return pd.read_csv(io.StringIO(content))

    # ------------------------------------------------------------------ #
    # Synthetic data generators (offline fallback)                         #
    # ------------------------------------------------------------------ #

    @staticmethod
    def _generate_synthetic_ai4i(n_samples: int = 10_000) -> pd.DataFrame:
        """
        Generate a realistic synthetic clone of the AI4I 2020 dataset.
        Mirrors the original column schema so downstream code requires
        zero changes.
        """
        rng = np.random.default_rng(42)

        product_types = rng.choice(["L", "M", "H"], size=n_samples, p=[0.5, 0.3, 0.2])
        type_factor = {"L": 1.0, "M": 0.9, "H": 0.8}
        factors = np.array([type_factor[t] for t in product_types])

        air_temp   = rng.normal(300.0, 2.0, n_samples)
        proc_temp  = air_temp + rng.normal(10.0, 1.0, n_samples)
        rot_speed  = rng.normal(1500 * factors, 100, n_samples).astype(int)
        torque     = rng.normal(40.0, 10.0, n_samples)
        tool_wear  = rng.integers(0, 250, n_samples)

        # Failure probability influenced by sensor readings
        fail_score = (
            0.003 * (proc_temp - 308)
            + 0.0003 * (rot_speed - 1400) * torque / 9549
            + 0.0002 * tool_wear
            + rng.normal(0, 0.02, n_samples)
        )
        failure = (fail_score > 0.05).astype(int)

        df = pd.DataFrame(
            {
                "UDI": np.arange(1, n_samples + 1),
                "Product ID": [f"{t}{i:05d}" for t, i in zip(product_types, range(n_samples))],
                "Type": product_types,
                "Air temperature [K]": air_temp.round(1),
                "Process temperature [K]": proc_temp.round(1),
                "Rotational speed [rpm]": rot_speed,
                "Torque [Nm]": torque.round(1),
                "Tool wear [min]": tool_wear,
                "Machine failure": failure,
                "TWF": 0,
                "HDF": 0,
                "PWF": 0,
                "OSF": 0,
                "RNF": 0,
            }
        )

        logger.info(
            "Generated synthetic AI4I dataset — %d samples, %.2f%% failure rate",
            n_samples,
            failure.mean() * 100,
        )
        return df

    @staticmethod
    def _generate_synthetic_cmapss(n_units: int = 100, max_cycles: int = 300) -> pd.DataFrame:
        """Generate a simple synthetic CMAPSS-style dataset."""
        rng = np.random.default_rng(42)
        rows = []
        for unit in range(1, n_units + 1):
            n_cycles = rng.integers(100, max_cycles)
            for cycle in range(1, n_cycles + 1):
                degradation = cycle / n_cycles
                sensors = {f"s_{i}": rng.normal(50 + i * degradation, 2) for i in range(1, 22)}
                rows.append({"unit": unit, "cycle": cycle, **sensors,
                              "label": int(n_cycles - cycle <= 30)})
        return pd.DataFrame(rows)
