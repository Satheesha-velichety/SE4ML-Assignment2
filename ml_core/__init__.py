"""
ML Core Package

A modular, OOP-based machine learning pipeline for chronic disease prediction.

This package provides well-structured components for:
- Data ingestion and validation
- Feature engineering and preprocessing
- Model training and evaluation
- Model inference and predictions

Usage:
    from ml_core import DataIngestion, FeatureEngineer, ModelTrainer, ModelPredictor
    from ml_core.config import MLConfig

    # Initialize components
    config = MLConfig()
    data_ingestion = DataIngestion(config.data)
    feature_engineer = FeatureEngineer(config.features)
    trainer = ModelTrainer(config.model)

    # Run pipeline
    X_train, X_test, y_train, y_test = data_ingestion.run()
    X_train_processed = feature_engineer.fit_transform(X_train, y_train)
    X_test_processed = feature_engineer.transform(X_test)
    trainer.train(X_train_processed, y_train)
"""

__version__ = "1.0.0"
__author__ = "SE4ML Assignment"

# Import main classes for easy access
from .config import (
    MLConfig,
    DataConfig,
    FeatureConfig,
    ModelConfig,
    InferenceConfig,
    default_config,
)

from .data_ingestion import DataIngestion, DataLoader, DataValidator, DataSplitter

from .feature_engineering import FeatureEngineer, FeatureScaler, MissingValueHandler

from .model_training import ModelTrainer, ModelEvaluator, ModelFactory

from .inference import ModelPredictor, PredictionService

from .utils import MLLogger, ProgressTracker, ensure_directory, save_json, load_json

# Define what gets imported with "from ml_core import *"
__all__ = [
    # Config classes
    "MLConfig",
    "DataConfig",
    "FeatureConfig",
    "ModelConfig",
    "InferenceConfig",
    "default_config",
    # Data ingestion classes
    "DataIngestion",
    "DataLoader",
    "DataValidator",
    "DataSplitter",
    # Feature engineering classes
    "FeatureEngineer",
    "FeatureScaler",
    "MissingValueHandler",
    # Model training classes
    "ModelTrainer",
    "ModelEvaluator",
    "ModelFactory",
    # Inference classes
    "ModelPredictor",
    "PredictionService",
    # Utility functions
    "MLLogger",
    "ProgressTracker",
    "ensure_directory",
    "save_json",
    "load_json",
]
