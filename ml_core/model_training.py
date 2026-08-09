"""
Model training module for the ML pipeline.

This module handles model training, evaluation, and persistence using
OOP principles with support for multiple model types.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Dict, Any, Union, Tuple
from abc import ABC, abstractmethod
import joblib

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

from .config import ModelConfig
from .utils import MLLogger, ensure_directory, ProgressTracker


class BaseModel(ABC):
    """Abstract base class for ML models."""

    @abstractmethod
    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Train the model."""
        pass

    @abstractmethod
    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Make predictions."""
        pass

    @abstractmethod
    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Get prediction probabilities."""
        pass


class ModelFactory:
    """Factory class for creating different model types."""

    @staticmethod
    def create_model(model_type: str, hyperparameters: Dict[str, Any]) -> BaseModel:
        """
        Create a model instance based on type.

        Args:
            model_type: Type of model to create
            hyperparameters: Model hyperparameters

        Returns:
            Model instance

        Raises:
            ValueError: If model type is unknown
        """
        models = {
            "random_forest": RandomForestClassifier,
            "logistic_regression": LogisticRegression,
            "svm": SVC,
        }

        if model_type not in models:
            raise ValueError(
                f"Unknown model type: {model_type}. " f"Available: {list(models.keys())}"
            )

        return models[model_type](**hyperparameters)


class ModelEvaluator:
    """Evaluates model performance with comprehensive metrics."""

    def __init__(self, logger=None):
        """
        Initialize model evaluator.

        Args:
            logger: Logger instance
        """
        self.logger = logger or MLLogger.get_logger(__name__)

    def evaluate(
        self, model, X: pd.DataFrame, y: pd.Series, dataset_name: str = "test"
    ) -> Dict[str, Any]:
        """
        Evaluate model performance.

        Args:
            model: Trained model
            X: Features
            y: True labels
            dataset_name: Name of the dataset (for logging)

        Returns:
            Dictionary of evaluation metrics
        """
        self.logger.info(f"Evaluating model on {dataset_name} set")

        # Make predictions
        y_pred = model.predict(X)

        # Calculate metrics
        metrics = {
            "accuracy": accuracy_score(y, y_pred),
            "precision": precision_score(y, y_pred, average="weighted", zero_division=0),
            "recall": recall_score(y, y_pred, average="weighted", zero_division=0),
            "f1_score": f1_score(y, y_pred, average="weighted", zero_division=0),
        }

        # Log metrics
        self.logger.info(f"\n{dataset_name.upper()} SET METRICS:")
        self.logger.info(f"  Accuracy:  {metrics['accuracy']:.4f}")
        self.logger.info(f"  Precision: {metrics['precision']:.4f}")
        self.logger.info(f"  Recall:    {metrics['recall']:.4f}")
        self.logger.info(f"  F1-Score:  {metrics['f1_score']:.4f}")

        # Classification report
        report = classification_report(y, y_pred)
        self.logger.info(f"\nCLASSIFICATION REPORT:\n{report}")

        # Confusion matrix
        cm = confusion_matrix(y, y_pred)
        self.logger.info(f"\nCONFUSION MATRIX:\n{cm}")

        return metrics

    def compare_models(self, metrics_list: list) -> None:
        """
        Compare performance of multiple models.

        Args:
            metrics_list: List of (model_name, metrics_dict) tuples
        """
        self.logger.info("\n" + "=" * 60)
        self.logger.info("MODEL COMPARISON")
        self.logger.info("=" * 60)

        for model_name, metrics in metrics_list:
            self.logger.info(f"\n{model_name}:")
            for metric_name, value in metrics.items():
                self.logger.info(f"  {metric_name}: {value:.4f}")


class ModelTrainer:
    """
    Main model training class that orchestrates the training pipeline.

    This class handles model creation, training, evaluation, and persistence.
    """

    def __init__(self, config: Optional[ModelConfig] = None):
        """
        Initialize model trainer.

        Args:
            config: Model configuration (uses default if not provided)
        """
        from .config import default_config

        self.config = config or default_config.model
        self.logger = MLLogger.get_logger(__name__)
        self.progress = ProgressTracker(self.logger)

        self.model = None
        self.evaluator = ModelEvaluator(self.logger)
        self._is_trained = False

    def create_model(self) -> None:
        """Create a new model instance based on configuration."""
        self.logger.info(f"Creating {self.config.model_type} model")

        self.model = ModelFactory.create_model(self.config.model_type, self.config.hyperparameters)

        self.logger.info(f"Model created with hyperparameters: {self.config.hyperparameters}")

    def train(
        self,
        X_train: pd.DataFrame,
        y_train: pd.Series,
        X_val: Optional[pd.DataFrame] = None,
        y_val: Optional[pd.Series] = None,
    ) -> None:
        """
        Train the model.

        Args:
            X_train: Training features
            y_train: Training labels
            X_val: Validation features (optional)
            y_val: Validation labels (optional)
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting Model Training")
        self.logger.info("=" * 60)

        # Create model if not already created
        if self.model is None:
            self.create_model()

        # Train the model
        self.progress.log_step("Training model", "started")
        self.logger.info(f"Training on {len(X_train)} samples")

        self.model.fit(X_train, y_train)

        self._is_trained = True
        self.progress.log_step("Model training", "completed")

        # Evaluate on training set
        _ = self.evaluator.evaluate(self.model, X_train, y_train, "training")

        # Evaluate on validation set if provided
        if X_val is not None and y_val is not None:
            _ = self.evaluator.evaluate(self.model, X_val, y_val, "validation")

        self.logger.info("=" * 60)
        self.logger.info("Model Training Completed")
        self.logger.info("=" * 60)

    def evaluate(self, X: pd.DataFrame, y: pd.Series, dataset_name: str = "test") -> Dict[str, Any]:
        """
        Evaluate the trained model.

        Args:
            X: Features
            y: True labels
            dataset_name: Name of the dataset

        Returns:
            Dictionary of evaluation metrics

        Raises:
            RuntimeError: If model is not trained
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained before evaluation")

        return self.evaluator.evaluate(self.model, X, y, dataset_name)

    def save_model(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Save the trained model.

        Args:
            path: Path to save the model (uses config default if not provided)

        Raises:
            RuntimeError: If model is not trained
        """
        if not self._is_trained:
            raise RuntimeError("Cannot save untrained model")

        path = Path(path) if path else self.config.model_save_path
        ensure_directory(path.parent)

        joblib.dump(self.model, path)
        self.logger.info(f"Model saved to {path}")

    def load_model(self, path: Optional[Union[str, Path]] = None) -> None:
        """
        Load a trained model.

        Args:
            path: Path to the saved model (uses config default if not provided)

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        path = Path(path) if path else self.config.model_save_path

        if not path.exists():
            raise FileNotFoundError(f"Model not found at {path}")

        self.model = joblib.load(path)
        self._is_trained = True
        self.logger.info(f"Model loaded from {path}")

    def save_test_data(
        self, X_test: pd.DataFrame, y_test: pd.Series, path: Optional[Union[str, Path]] = None
    ) -> None:
        """
        Save test data for later evaluation.

        Args:
            X_test: Test features
            y_test: Test labels
            path: Path to save test data (uses config default if not provided)
        """
        path = Path(path) if path else self.config.test_data_save_path
        ensure_directory(path.parent)

        test_data = {"X_test": X_test, "y_test": y_test}
        joblib.dump(test_data, path)
        self.logger.info(f"Test data saved to {path}")

    @staticmethod
    def load_test_data(path: Union[str, Path]) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Load saved test data.

        Args:
            path: Path to the saved test data

        Returns:
            Tuple of (X_test, y_test)

        Raises:
            FileNotFoundError: If test data file doesn't exist
        """
        path = Path(path)

        if not path.exists():
            raise FileNotFoundError(f"Test data not found at {path}")

        test_data = joblib.load(path)
        return test_data["X_test"], test_data["y_test"]

    def get_feature_importance(self, feature_names: list) -> pd.DataFrame:
        """
        Get feature importance (if supported by the model).

        Args:
            feature_names: List of feature names

        Returns:
            DataFrame with feature importances

        Raises:
            RuntimeError: If model is not trained
            AttributeError: If model doesn't support feature importance
        """
        if not self._is_trained:
            raise RuntimeError("Model must be trained first")

        if not hasattr(self.model, "feature_importances_"):
            raise AttributeError(f"{self.config.model_type} doesn't support feature importance")

        importance_df = pd.DataFrame(
            {"feature": feature_names, "importance": self.model.feature_importances_}
        ).sort_values("importance", ascending=False)

        self.logger.info("\nFEATURE IMPORTANCE:")
        for _, row in importance_df.iterrows():
            self.logger.info(f"  {row['feature']}: {row['importance']:.4f}")

        return importance_df
