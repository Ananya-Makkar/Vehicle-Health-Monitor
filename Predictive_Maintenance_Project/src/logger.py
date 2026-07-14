"""
src/logger.py
-------------
Centralized logging configuration for the entire project.
Call `get_logger(__name__)` at the top of every module.
"""

import logging
import sys
from pathlib import Path
from logging.handlers import RotatingFileHandler
from typing import Optional

import config


def get_logger(name: str, log_file: Optional[Path] = None) -> logging.Logger:
    """
    Return a named logger configured with both console and file handlers.

    Parameters
    ----------
    name : str
        Logger name – pass ``__name__`` from the calling module.
    log_file : Path, optional
        Override the default log file path from config.

    Returns
    -------
    logging.Logger
        Fully configured logger instance.
    """
    logger = logging.getLogger(name)

    # Avoid adding duplicate handlers on repeated calls
    if logger.handlers:
        return logger

    log_level = getattr(logging, config.LOG_LEVEL.upper(), logging.INFO)
    logger.setLevel(log_level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # ── Console handler ──────────────────────────────────────────────────────
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # ── Rotating file handler ────────────────────────────────────────────────
    _log_file = log_file or config.LOG_FILE
    try:
        file_handler = RotatingFileHandler(
            filename=str(_log_file),
            maxBytes=10 * 1024 * 1024,   # 10 MB
            backupCount=5,
            encoding="utf-8",
        )
        file_handler.setLevel(log_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    except OSError as exc:
        logger.warning("Could not create file handler for %s: %s", _log_file, exc)

    return logger
