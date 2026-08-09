"""
Feature engineering module for the ML pipeline.

This module handles preprocessing, feature transformation, and scaling
using OOP principles with extensible design.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Union
from abc import ABC, abstractmethod
import joblib

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.base import BaseEstimator

from .config import FeatureConfig
from .utils import MLLogger, ensure_directory


class BasePreprocessor(ABC):
    """Abstract base class for preprocessors."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """Fit the preprocessor to the data."""
        pass

    @abstractmethod
    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform the data."""
        pass

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """Fit and transform the data."""
        self.fit(X, y)
        return self.transform(X)


class MissingValueHandler(BasePreprocessor):
    """Handles missing values in the dataset."""

    def __init__(self, strategy: str = "median", logger=None):
        """
        Initialize missing value handler.

        Args:
            strategy: Strategy to handle missing values ('mean', 'median', 'zero')
            logger: Logger instance
        """
        self.strategy = strategy
        self.logger = logger or MLLogger.get_logger(__name__)
        self.fill_values_ = {}

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Learn the fill values from training data.

        Args:
            X: Training features
            y: Target (not used)

        Returns:
            self
        """
        if self.strategy == "mean":
            self.fill_values_ = X.mean().to_dict()
        elif self.strategy == "median":
            self.fill_values_ = X.median().to_dict()
        elif self.strategy == "zero":
            self.fill_values_ = {col: 0 for col in X.columns}
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        self.logger.info(f"Learned fill values using '{self.strategy}' strategy")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Fill missing values in the data.

        Args:
            X: Features to transform

        Returns:
            Transformed features
        """
        X_transformed = X.copy()

        # Count missing values before
        missing_before = X_transformed.isnull().sum().sum()

        if missing_before > 0:
            X_transformed = X_transformed.fillna(self.fill_values_)
            missing_after = X_transformed.isnull().sum().sum()
            self.logger.info(
                f"Filled {missing_before - missing_after} missing values "
                f"using '{self.strategy}' strategy"
            )

        return X_transformed


class FeatureScaler(BasePreprocessor):
    """Scales features using various scaling strategies."""

    def __init__(
        self, scaler_type: str = "standard", features_to_scale: Optional[list] = None, logger=None
    ):
        """
        Initialize feature scaler.

        Args:
            scaler_type: Type of scaler ('standard', 'minmax', 'robust')
            features_to_scale: List of features to scale (None = all features)
            logger: Logger instance
        """
        self.scaler_type = scaler_type
        self.features_to_scale = features_to_scale
        self.logger = logger or MLLogger.get_logger(__name__)
        self.scaler = self._get_scaler()
        self._is_fitted = False

    def _get_scaler(self) -> BaseEstimator:
        """Get the appropriate scaler based on type."""
        scalers = {"standard": StandardScaler(), "minmax": MinMaxScaler(), "robust": RobustScaler()}

        if self.scaler_type not in scalers:
            raise ValueError(
                f"Unknown scaler type: {self.scaler_type}. " f"Available: {list(scalers.keys())}"
            )

        return scalers[self.scaler_type]

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fit the scaler to the training data.

        Args:
            X: Training features
            y: Target (not used)

        Returns:
            self
        """
        features = self.features_to_scale or X.columns.tolist()

        # Validate features exist
        missing_features = set(features) - set(X.columns)
        if missing_features:
            raise ValueError(f"Features not found in data: {missing_features}")

        self.scaler.fit(X[features])
        self._is_fitted = True
        self.logger.info(f"Fitted {self.scaler_type} scaler on {len(features)} features")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Scale the features.

        Args:
            X: Features to transform

        Returns:
            Scaled features
        """
        if not self._is_fitted:
            raise RuntimeError("Scaler must be fitted before transform")

        X_transformed = X.copy()
        features = self.features_to_scale or X.columns.tolist()

        X_transformed[features] = self.scaler.transform(X[features])

        self.logger.info(f"Scaled {len(features)} features using {self.scaler_type} scaler")
        return X_transformed

    def save(self, path: Union[str, Path]) -> None:
        """
        Save the fitted scaler.

        Args:
            path: Path to save the scaler
        """
        if not self._is_fitted:
            raise RuntimeError("Cannot save unfitted scaler")

        path = Path(path)
        ensure_directory(path.parent)
        joblib.dump(self.scaler, path)
        self.logger.info(f"Saved scaler to {path}")

    @classmethod
    def load(cls, path: Union[str, Path], scaler_type: str = "standard", logger=None):
        """
        Load a fitted scaler.

        Args:
            path: Path to the saved scaler
            scaler_type: Type of scaler
            logger: Logger instance

        Returns:
            Loaded FeatureScaler instance
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Scaler not found at {path}")

        instance = cls(scaler_type=scaler_type, logger=logger)
        instance.scaler = joblib.load(path)
        instance._is_fitted = True

        if logger:
            logger.info(f"Loaded scaler from {path}")

        return instance


class FeatureEngineer:
    """
    Main feature engineering class that orchestrates all preprocessing steps.

    This class follows the Pipeline pattern to chain multiple transformations.
    """

    def __init__(self, config: Optional[FeatureConfig] = None):
        """
        Initialize feature engineering pipeline.

        Args:
            config: Feature configuration (uses default if not provided)
        """
        from .config import default_config

        self.config = config or default_config.features
        self.logger = MLLogger.get_logger(__name__)

        # Initialize preprocessing components
        self.missing_handler = None
        self.scaler = None
        self._is_fitted = False

        if self.config.handle_missing:
            self.missing_handler = MissingValueHandler(
                strategy=self.config.fill_strategy, logger=self.logger
            )

        self.scaler = FeatureScaler(
            scaler_type=self.config.scaler_type,
            features_to_scale=self.config.features_to_scale,
            logger=self.logger,
        )

    def fit(self, X: pd.DataFrame, y: Optional[pd.Series] = None):
        """
        Fit all preprocessing components.

        Args:
            X: Training features
            y: Target (optional)

        Returns:
            self
        """
        self.logger.info("=" * 60)
        self.logger.info("Fitting Feature Engineering Pipeline")
        self.logger.info("=" * 60)

        X_transformed = X.copy()

        # Fit missing value handler
        if self.missing_handler:
            self.missing_handler.fit(X_transformed, y)
            X_transformed = self.missing_handler.transform(X_transformed)

        # Fit scaler
        self.scaler.fit(X_transformed, y)

        self._is_fitted = True
        self.logger.info("Feature engineering pipeline fitted successfully")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """
        Transform features using fitted pipeline.

        Args:
            X: Features to transform

        Returns:
            Transformed features
        """
        if not self._is_fitted:
            raise RuntimeError("Pipeline must be fitted before transform")

        X_transformed = X.copy()

        # Apply missing value handling
        if self.missing_handler:
            X_transformed = self.missing_handler.transform(X_transformed)

        # Apply scaling
        X_transformed = self.scaler.transform(X_transformed)

        return X_transformed

    def fit_transform(self, X: pd.DataFrame, y: Optional[pd.Series] = None) -> pd.DataFrame:
        """
        Fit and transform the data.

        Args:
            X: Training features
            y: Target (optional)

        Returns:
            Transformed features
        """
        self.fit(X, y)
        return self.transform(X)

    def save_scaler(self, path: Union[str, Path]) -> None:
        """
        Save the fitted scaler.

        Args:
            path: Path to save the scaler
        """
        self.scaler.save(path)

    def load_scaler(self, path: Union[str, Path]) -> None:
        """
        Load a fitted scaler.

        Args:
            path: Path to the saved scaler
        """
        self.scaler = FeatureScaler.load(
            path, scaler_type=self.config.scaler_type, logger=self.logger
        )
        self._is_fitted = True
