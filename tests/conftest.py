"""
Pytest configuration and fixtures.

Shared fixtures for all tests.
"""

import pytest
import pandas as pd
import numpy as np
from pathlib import Path
import tempfile
import shutil

from ml_core import MLConfig, DataConfig, FeatureConfig, ModelConfig


@pytest.fixture
def sample_data():
    """Create sample diabetes dataset for testing."""
    np.random.seed(42)

    n_samples = 100

    data = {
        'Pregnancies': np.random.randint(0, 15, n_samples),
        'Glucose': np.random.uniform(50, 200, n_samples),
        'BloodPressure': np.random.uniform(40, 120, n_samples),
        'SkinThickness': np.random.uniform(0, 60, n_samples),
        'Insulin': np.random.uniform(0, 600, n_samples),
        'BMI': np.random.uniform(15, 50, n_samples),
        'DiabetesPedigreeFunction': np.random.uniform(0.0, 2.5, n_samples),
        'Age': np.random.randint(18, 80, n_samples),
        'Outcome': np.random.randint(0, 2, n_samples)
    }

    return pd.DataFrame(data)


@pytest.fixture
def sample_features(sample_data):
    """Extract features from sample data."""
    return sample_data.drop('Outcome', axis=1)


@pytest.fixture
def sample_target(sample_data):
    """Extract target from sample data."""
    return sample_data['Outcome']


@pytest.fixture
def small_batch_data():
    """Create a very small batch for overfitting tests."""
    data = {
        'Pregnancies': [1, 2, 3],
        'Glucose': [120.0, 140.0, 110.0],
        'BloodPressure': [70.0, 80.0, 65.0],
        'SkinThickness': [20.0, 25.0, 18.0],
        'Insulin': [80.0, 100.0, 75.0],
        'BMI': [25.5, 30.0, 22.0],
        'DiabetesPedigreeFunction': [0.5, 0.6, 0.4],
        'Age': [30, 45, 28],
        'Outcome': [0, 1, 0]
    }

    df = pd.DataFrame(data)
    X = df.drop('Outcome', axis=1)
    y = df['Outcome']

    return X, y


@pytest.fixture
def test_config():
    """Create test configuration."""
    config = MLConfig()

    # Override paths for testing
    config.model.model_save_path = Path('test_models/test_model.pkl')
    config.model.scaler_save_path = Path('test_models/test_scaler.pkl')
    config.model.test_data_save_path = Path('test_models/test_data.pkl')

    return config


@pytest.fixture
def temp_model_dir(tmp_path):
    """Create temporary directory for model artifacts."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    yield model_dir
    # Cleanup is automatic with tmp_path


@pytest.fixture
def trained_model_artifacts(sample_features, sample_target, temp_model_dir):
    """
    Create and save trained model artifacts for testing.

    Returns paths to saved model, scaler, and test data.
    """
    from ml_core import FeatureEngineer, ModelTrainer
    from sklearn.model_selection import train_test_split

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        sample_features, sample_target, test_size=0.2, random_state=42
    )

    # Feature engineering
    engineer = FeatureEngineer()
    X_train_proc = engineer.fit_transform(X_train, y_train)
    X_test_proc = engineer.transform(X_test)

    # Train model
    trainer = ModelTrainer()
    trainer.train(X_train_proc, y_train)

    # Save artifacts
    model_path = temp_model_dir / "model.pkl"
    scaler_path = temp_model_dir / "scaler.pkl"
    test_data_path = temp_model_dir / "test_data.pkl"

    trainer.save_model(model_path)
    engineer.save_scaler(scaler_path)
    trainer.save_test_data(X_test_proc, y_test, test_data_path)

    return {
        'model_path': model_path,
        'scaler_path': scaler_path,
        'test_data_path': test_data_path,
        'X_test': X_test_proc,
        'y_test': y_test
    }


@pytest.fixture
def invalid_data():
    """Create invalid data for validation testing."""
    return {
        'missing_column': pd.DataFrame({
            'Glucose': [120.0],
            'BMI': [25.5]
            # Missing required columns
        }),
        'negative_values': pd.DataFrame({
            'Pregnancies': [-1],  # Invalid: negative
            'Glucose': [120.0],
            'BloodPressure': [70.0],
            'SkinThickness': [20.0],
            'Insulin': [80.0],
            'BMI': [25.5],
            'DiabetesPedigreeFunction': [0.5],
            'Age': [30]
        }),
        'out_of_range': pd.DataFrame({
            'Pregnancies': [1],
            'Glucose': [500.0],  # Invalid: too high
            'BloodPressure': [70.0],
            'SkinThickness': [20.0],
            'Insulin': [80.0],
            'BMI': [25.5],
            'DiabetesPedigreeFunction': [0.5],
            'Age': [30]
        }),
        'wrong_types': pd.DataFrame({
            'Pregnancies': ['one'],  # Invalid: string instead of int
            'Glucose': [120.0],
            'BloodPressure': [70.0],
            'SkinThickness': [20.0],
            'Insulin': [80.0],
            'BMI': [25.5],
            'DiabetesPedigreeFunction': [0.5],
            'Age': [30]
        })
    }
