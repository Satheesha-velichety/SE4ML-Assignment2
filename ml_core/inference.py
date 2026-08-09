"""
Inference module for the ML pipeline.

This module handles model loading and making predictions on new data
with proper preprocessing and error handling.
"""

import pandas as pd
from pathlib import Path
from typing import Optional, Union, Dict, Any, List
import joblib

from .config import InferenceConfig, FeatureConfig
from .feature_engineering import FeatureEngineer
from .utils import MLLogger, validate_file_exists


class ModelPredictor:
    """
    Handles model inference with preprocessing pipeline.

    This class ensures that predictions are made with the same
    preprocessing steps used during training.
    """

    def __init__(
        self,
        inference_config: Optional[InferenceConfig] = None,
        feature_config: Optional[FeatureConfig] = None,
    ):
        """
        Initialize model predictor.

        Args:
            inference_config: Inference configuration
            feature_config: Feature engineering configuration
        """
        from .config import default_config

        self.inference_config = inference_config or default_config.inference
        self.feature_config = feature_config or default_config.features
        self.logger = MLLogger.get_logger(__name__)

        self.model = None
        self.feature_engineer = None
        self._is_loaded = False

    def load_model(self, model_path: Optional[Union[str, Path]] = None) -> None:
        """
        Load the trained model.

        Args:
            model_path: Path to the saved model (uses config default if not provided)

        Raises:
            FileNotFoundError: If model file doesn't exist
        """
        model_path = Path(model_path) if model_path else self.inference_config.model_path

        validate_file_exists(model_path, "Model file")

        self.model = joblib.load(model_path)
        self.logger.info(f"Model loaded from {model_path}")

    def load_preprocessor(self, scaler_path: Optional[Union[str, Path]] = None) -> None:
        """
        Load the preprocessing pipeline.

        Args:
            scaler_path: Path to the saved scaler (uses config default if not provided)

        Raises:
            FileNotFoundError: If scaler file doesn't exist
        """
        scaler_path = Path(scaler_path) if scaler_path else self.inference_config.scaler_path

        validate_file_exists(scaler_path, "Scaler file")

        self.feature_engineer = FeatureEngineer(self.feature_config)
        self.feature_engineer.load_scaler(scaler_path)
        self.logger.info(f"Preprocessor loaded from {scaler_path}")

    def load_all(
        self,
        model_path: Optional[Union[str, Path]] = None,
        scaler_path: Optional[Union[str, Path]] = None,
    ) -> None:
        """
        Load both model and preprocessor.

        Args:
            model_path: Path to the saved model
            scaler_path: Path to the saved scaler
        """
        self.logger.info("=" * 60)
        self.logger.info("Loading Model and Preprocessor")
        self.logger.info("=" * 60)

        self.load_model(model_path)
        self.load_preprocessor(scaler_path)

        self._is_loaded = True
        self.logger.info("Model and preprocessor loaded successfully")

    def _validate_input(self, X: pd.DataFrame) -> None:
        """
        Validate input data format.

        Args:
            X: Input features

        Raises:
            ValueError: If input is invalid
        """
        if X.empty:
            raise ValueError("Input data is empty")

        expected_features = self.feature_config.features_to_scale
        if expected_features:
            missing_features = set(expected_features) - set(X.columns)
            if missing_features:
                raise ValueError(
                    f"Missing required features: {missing_features}. "
                    f"Expected features: {expected_features}"
                )

    def predict(
        self,
        X: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
        return_probabilities: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Make predictions on new data.

        Args:
            X: Input data (DataFrame, dict, or list of dicts)
            return_probabilities: Whether to return prediction probabilities

        Returns:
            Dictionary with predictions and optionally probabilities

        Raises:
            RuntimeError: If model/preprocessor not loaded
            ValueError: If input is invalid
        """
        if not self._is_loaded:
            raise RuntimeError(
                "Model and preprocessor must be loaded before making predictions. "
                "Call load_all() first."
            )

        return_proba = (
            return_probabilities
            if return_probabilities is not None
            else self.inference_config.return_probabilities
        )

        # Convert input to DataFrame if needed
        X_df = self._prepare_input(X)

        # Validate input
        self._validate_input(X_df)

        # Preprocess features
        X_processed = self.feature_engineer.transform(X_df)

        # Make predictions
        predictions = self.model.predict(X_processed)

        result = {"predictions": predictions.tolist()}

        # Add probabilities if requested and supported
        if return_proba and hasattr(self.model, "predict_proba"):
            probabilities = self.model.predict_proba(X_processed)
            result["probabilities"] = probabilities.tolist()

        self.logger.info(f"Made predictions for {len(X_df)} samples")

        return result

    def _prepare_input(
        self, X: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]]
    ) -> pd.DataFrame:
        """
        Convert various input formats to DataFrame.

        Args:
            X: Input data in various formats

        Returns:
            DataFrame with features
        """
        if isinstance(X, pd.DataFrame):
            return X

        elif isinstance(X, dict):
            # Single sample as dictionary
            if "features" in X:
                # Format: {"features": [val1, val2, ...]}
                features = X["features"]
                feature_names = self.feature_config.features_to_scale
                return pd.DataFrame([features], columns=feature_names)
            else:
                # Format: {"Pregnancies": val1, "Glucose": val2, ...}
                return pd.DataFrame([X])

        elif isinstance(X, list):
            # Multiple samples as list of dicts or list of lists
            if isinstance(X[0], dict):
                return pd.DataFrame(X)
            elif isinstance(X[0], (list, tuple)):
                feature_names = self.feature_config.features_to_scale
                return pd.DataFrame(X, columns=feature_names)
            else:
                raise ValueError(f"Unsupported list element type: {type(X[0])}")

        else:
            raise ValueError(
                f"Unsupported input type: {type(X)}. " "Expected DataFrame, dict, or list."
            )

    def predict_single(
        self,
        sample: Union[Dict[str, Any], List[float]],
        return_probabilities: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Make prediction for a single sample.

        Args:
            sample: Single sample (dict or list)
            return_probabilities: Whether to return probabilities

        Returns:
            Dictionary with prediction and optionally probability
        """
        if isinstance(sample, list):
            sample = {"features": sample}

        result = self.predict([sample], return_probabilities)

        return {
            "prediction": result["predictions"][0],
            "probability": result.get("probabilities", [[]])[0],
        }

    def predict_batch(
        self,
        samples: List[Union[Dict[str, Any], List[float]]],
        return_probabilities: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """
        Make predictions for multiple samples.

        Args:
            samples: List of samples
            return_probabilities: Whether to return probabilities

        Returns:
            Dictionary with predictions and optionally probabilities
        """
        return self.predict(samples, return_probabilities)


class PredictionService:
    """
    High-level prediction service for easy integration.

    This class provides a simple interface for loading models
    and making predictions, suitable for API services.
    """

    def __init__(self, model_path: Union[str, Path], scaler_path: Union[str, Path]):
        """
        Initialize prediction service.

        Args:
            model_path: Path to the trained model
            scaler_path: Path to the fitted scaler
        """
        self.logger = MLLogger.get_logger(__name__)
        self.predictor = ModelPredictor()

        # Load model and preprocessor
        try:
            self.predictor.load_all(model_path, scaler_path)
            self.logger.info("Prediction service initialized successfully")
        except Exception as e:
            self.logger.error(f"Failed to initialize prediction service: {e}")
            raise

    def predict(
        self,
        data: Union[pd.DataFrame, Dict[str, Any], List[Dict[str, Any]]],
        return_probabilities: bool = True,
    ) -> Dict[str, Any]:
        """
        Make predictions on input data.

        Args:
            data: Input data
            return_probabilities: Whether to return probabilities

        Returns:
            Predictions and optionally probabilities
        """
        try:
            return self.predictor.predict(data, return_probabilities)
        except Exception as e:
            self.logger.error(f"Prediction failed: {e}")
            raise

    def health_check(self) -> Dict[str, str]:
        """
        Check if the service is ready.

        Returns:
            Dictionary with service status
        """
        if self.predictor._is_loaded:
            return {"status": "ready", "message": "Service is ready for predictions"}
        else:
            return {"status": "not_ready", "message": "Model or preprocessor not loaded"}
