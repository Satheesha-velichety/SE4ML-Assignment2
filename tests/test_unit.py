"""
Unit Tests - Testing individual components in isolation.

These tests verify that individual classes and functions work correctly.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path

from ml_core import (
    DataLoader,
    DataValidator,
    DataSplitter,
    FeatureScaler,
    MissingValueHandler,
    FeatureEngineer,
    ModelTrainer,
    ModelEvaluator,
    DataConfig,
    FeatureConfig,
    ModelConfig
)


# ==================== Data Ingestion Tests ====================

class TestDataLoader:
    """Unit tests for DataLoader class."""

    def test_load_from_url_success(self):
        """Test successful data loading from URL."""
        config = DataConfig()
        loader = DataLoader(config)

        df = loader.load_from_url()

        assert isinstance(df, pd.DataFrame)
        assert not df.empty
        assert len(df.columns) == len(config.column_names)

    @pytest.mark.skip(reason="Network-dependent test - invalid URLs may hang or timeout unpredictably")
    def test_load_from_url_invalid(self):
        """Test loading from invalid URL raises error."""
        config = DataConfig()
        loader = DataLoader(config)

        with pytest.raises(Exception):
            loader.load_from_url("http://invalid-url-that-does-not-exist.com/data.csv")

    def test_load_from_file_not_found(self):
        """Test loading from non-existent file raises FileNotFoundError."""
        config = DataConfig()
        loader = DataLoader(config)

        with pytest.raises(FileNotFoundError):
            loader.load_from_file("nonexistent_file.csv")


class TestDataValidator:
    """Unit tests for DataValidator class."""

    def test_validate_dataframe_success(self, sample_data):
        """Test validation of valid DataFrame."""
        config = DataConfig()
        validator = DataValidator(config)

        result = validator.validate_dataframe(sample_data)

        assert result is True

    def test_validate_dataframe_empty(self):
        """Test validation fails for empty DataFrame."""
        config = DataConfig()
        validator = DataValidator(config)

        empty_df = pd.DataFrame()

        with pytest.raises(ValueError, match="DataFrame is empty"):
            validator.validate_dataframe(empty_df)

    def test_validate_dataframe_missing_columns(self):
        """Test validation fails for missing columns."""
        config = DataConfig()
        validator = DataValidator(config)

        incomplete_df = pd.DataFrame({
            'Glucose': [120],
            'BMI': [25]
        })

        with pytest.raises(ValueError, match="Missing columns"):
            validator.validate_dataframe(incomplete_df)

    def test_check_missing_values(self, sample_data):
        """Test missing value detection."""
        config = DataConfig()
        validator = DataValidator(config)

        # Add some missing values
        data_with_missing = sample_data.copy()
        data_with_missing.loc[0, 'Glucose'] = np.nan
        data_with_missing.loc[1, 'BMI'] = np.nan

        # Should not raise, just log warnings
        validator.check_missing_values(data_with_missing)


class TestDataSplitter:
    """Unit tests for DataSplitter class."""

    def test_split_data_default(self, sample_data):
        """Test data splitting with default parameters."""
        config = DataConfig()
        splitter = DataSplitter(config)

        X_train, X_test, y_train, y_test = splitter.split_data(sample_data)

        assert len(X_train) + len(X_test) == len(sample_data)
        assert len(X_train) == len(y_train)
        assert len(X_test) == len(y_test)
        assert isinstance(X_train, pd.DataFrame)
        assert isinstance(y_train, pd.Series)

    def test_split_data_test_size(self, sample_data):
        """Test split respects test_size parameter."""
        config = DataConfig(test_size=0.3)
        splitter = DataSplitter(config)

        X_train, X_test, y_train, y_test = splitter.split_data(sample_data)

        test_ratio = len(X_test) / len(sample_data)
        assert abs(test_ratio - 0.3) < 0.05  # Allow 5% tolerance


# ==================== Feature Engineering Tests ====================

class TestMissingValueHandler:
    """Unit tests for MissingValueHandler class."""

    def test_fit_median_strategy(self, sample_features):
        """Test fitting with median strategy."""
        handler = MissingValueHandler(strategy='median')
        handler.fit(sample_features)

        assert len(handler.fill_values_) == len(sample_features.columns)
        assert all(v is not None for v in handler.fill_values_.values())

    def test_transform_fills_missing(self):
        """Test that transform fills missing values."""
        df = pd.DataFrame({
            'A': [1, 2, np.nan, 4],
            'B': [5, np.nan, 7, 8]
        })

        handler = MissingValueHandler(strategy='mean')
        handler.fit(df)
        result = handler.transform(df)

        assert result.isnull().sum().sum() == 0  # No missing values

    def test_invalid_strategy(self):
        """Test invalid strategy raises error."""
        handler = MissingValueHandler(strategy='invalid_strategy')

        with pytest.raises(ValueError, match="Unknown strategy"):
            handler.fit(pd.DataFrame({'A': [1, 2, 3]}))


class TestFeatureScaler:
    """Unit tests for FeatureScaler class."""

    def test_fit_standard_scaler(self, sample_features):
        """Test fitting with standard scaler."""
        scaler = FeatureScaler(scaler_type='standard')
        scaler.fit(sample_features)

        assert scaler._is_fitted is True

    def test_transform_scales_data(self, sample_features):
        """Test that transform scales data correctly."""
        scaler = FeatureScaler(scaler_type='standard')
        scaler.fit(sample_features)
        result = scaler.transform(sample_features)

        # Standard scaler should produce mean ~0 and std ~1
        assert abs(result.mean().mean()) < 0.1
        assert abs(result.std().mean() - 1.0) < 0.2

    def test_transform_before_fit_raises_error(self, sample_features):
        """Test that transform before fit raises error."""
        scaler = FeatureScaler(scaler_type='standard')

        with pytest.raises(RuntimeError, match="must be fitted"):
            scaler.transform(sample_features)

    def test_invalid_scaler_type(self):
        """Test invalid scaler type raises error."""
        with pytest.raises(ValueError, match="Unknown scaler type"):
            FeatureScaler(scaler_type='invalid_scaler')


class TestFeatureEngineer:
    """Unit tests for FeatureEngineer class."""

    def test_fit_transform(self, sample_features, sample_target):
        """Test complete fit_transform pipeline."""
        engineer = FeatureEngineer()
        result = engineer.fit_transform(sample_features, sample_target)

        assert isinstance(result, pd.DataFrame)
        assert result.shape == sample_features.shape
        assert engineer._is_fitted is True

    def test_transform_after_fit(self, sample_features, sample_target):
        """Test transform after fit."""
        engineer = FeatureEngineer()
        engineer.fit(sample_features, sample_target)

        # Transform on new data
        new_data = sample_features.head(10)
        result = engineer.transform(new_data)

        assert isinstance(result, pd.DataFrame)
        assert len(result) == 10


# ==================== Model Training Tests ====================

class TestModelTrainer:
    """Unit tests for ModelTrainer class."""

    def test_create_model(self):
        """Test model creation."""
        trainer = ModelTrainer()
        trainer.create_model()

        assert trainer.model is not None

    def test_train_model(self, sample_features, sample_target):
        """Test model training."""
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            sample_features, sample_target, test_size=0.2, random_state=42
        )

        trainer = ModelTrainer()
        trainer.train(X_train, y_train)

        assert trainer._is_trained is True
        assert trainer.model is not None

    def test_evaluate_model(self, sample_features, sample_target):
        """Test model evaluation."""
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            sample_features, sample_target, test_size=0.2, random_state=42
        )

        trainer = ModelTrainer()
        trainer.train(X_train, y_train)
        metrics = trainer.evaluate(X_test, y_test)

        assert 'accuracy' in metrics
        assert 'precision' in metrics
        assert 'recall' in metrics
        assert 'f1_score' in metrics
        assert 0 <= metrics['accuracy'] <= 1

    def test_evaluate_before_train_raises_error(self, sample_features, sample_target):
        """Test that evaluate before train raises error."""
        trainer = ModelTrainer()

        with pytest.raises(RuntimeError, match="must be trained"):
            trainer.evaluate(sample_features, sample_target)


class TestModelEvaluator:
    """Unit tests for ModelEvaluator class."""

    def test_evaluate_returns_metrics(self, sample_features, sample_target):
        """Test evaluation returns all required metrics."""
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            sample_features, sample_target, test_size=0.2, random_state=42
        )

        model = RandomForestClassifier(random_state=42)
        model.fit(X_train, y_train)

        evaluator = ModelEvaluator()
        metrics = evaluator.evaluate(model, X_test, y_test)

        required_metrics = ['accuracy', 'precision', 'recall', 'f1_score']
        for metric in required_metrics:
            assert metric in metrics
            assert 0 <= metrics[metric] <= 1


# ==================== Configuration Tests ====================

class TestDataConfig:
    """Unit tests for DataConfig class."""

    def test_default_values(self):
        """Test DataConfig default values."""
        config = DataConfig()

        assert config.test_size == 0.2
        assert config.random_state == 42
        assert len(config.column_names) == 9
        assert config.target_column == 'Outcome'

    def test_custom_values(self):
        """Test DataConfig with custom values."""
        config = DataConfig(test_size=0.3, random_state=123)

        assert config.test_size == 0.3
        assert config.random_state == 123


class TestFeatureConfig:
    """Unit tests for FeatureConfig class."""

    def test_default_values(self):
        """Test FeatureConfig default values."""
        config = FeatureConfig()

        assert config.scaler_type == 'standard'
        assert config.handle_missing is True
        assert len(config.features_to_scale) == 8


class TestModelConfig:
    """Unit tests for ModelConfig class."""

    def test_default_values(self):
        """Test ModelConfig default values."""
        config = ModelConfig()

        assert config.model_type == 'random_forest'
        assert 'n_estimators' in config.hyperparameters
        assert config.model_save_path.name == 'diabetes_model.pkl'

    def test_post_init_creates_directory(self, tmp_path):
        """Test that ModelConfig creates model directory."""
        model_path = tmp_path / "models" / "model.pkl"
        config = ModelConfig(model_save_path=model_path)

        assert model_path.parent.exists()
