"""
Utility functions for the ML pipeline.

This module provides shared utilities including logging configuration,
file operations, and common helper functions.
"""

import logging
import sys
from pathlib import Path
from typing import Any
import json


class MLLogger:
    """Centralized logging configuration for ML pipeline."""

    _loggers = {}

    @classmethod
    def get_logger(cls, name: str, level: str = "INFO") -> logging.Logger:
        """
        Get or create a logger instance.

        Args:
            name: Logger name (typically __name__ of the module)
            level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)

        Returns:
            Configured logger instance
        """
        if name in cls._loggers:
            return cls._loggers[name]

        logger = logging.getLogger(name)
        logger.setLevel(getattr(logging, level.upper()))

        # Avoid duplicate handlers
        if not logger.handlers:
            # Console handler with formatting
            handler = logging.StreamHandler(sys.stdout)
            handler.setLevel(getattr(logging, level.upper()))

            formatter = logging.Formatter(
                fmt="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
                datefmt="%Y-%m-%d %H:%M:%S",
            )
            handler.setFormatter(formatter)
            logger.addHandler(handler)

        cls._loggers[name] = logger
        return logger


def ensure_directory(path: Path) -> None:
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path to ensure exists
    """
    path.mkdir(parents=True, exist_ok=True)


def save_json(data: Any, file_path: Path) -> None:
    """
    Save data as JSON file.

    Args:
        data: Data to save (must be JSON serializable)
        file_path: Path to save the JSON file
    """
    ensure_directory(file_path.parent)
    with open(file_path, "w") as f:
        json.dump(data, f, indent=2)


def load_json(file_path: Path) -> Any:
    """
    Load data from JSON file.

    Args:
        file_path: Path to the JSON file

    Returns:
        Loaded data

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if not file_path.exists():
        raise FileNotFoundError(f"JSON file not found: {file_path}")

    with open(file_path, "r") as f:
        return json.load(f)


def validate_file_exists(file_path: Path, file_description: str = "File") -> None:
    """
    Validate that a file exists.

    Args:
        file_path: Path to validate
        file_description: Description of the file for error messages

    Raises:
        FileNotFoundError: If file doesn't exist
    """
    if not file_path.exists():
        raise FileNotFoundError(
            f"{file_description} not found at: {file_path}. "
            f"Please ensure the file exists before proceeding."
        )


class ProgressTracker:
    """Simple progress tracker for ML operations."""

    def __init__(self, logger: logging.Logger):
        """
        Initialize progress tracker.

        Args:
            logger: Logger instance for outputting progress
        """
        self.logger = logger

    def log_step(self, step: str, status: str = "started") -> None:
        """
        Log a pipeline step.

        Args:
            step: Description of the step
            status: Status ('started', 'completed', 'failed')
        """
        symbols = {"started": "▶", "completed": "✓", "failed": "✗"}
        symbol = symbols.get(status, "•")
        self.logger.info(f"{symbol} {step}")

    def log_metric(self, metric_name: str, value: Any) -> None:
        """
        Log a metric value.

        Args:
            metric_name: Name of the metric
            value: Metric value
        """
        self.logger.info(f"  {metric_name}: {value}")
