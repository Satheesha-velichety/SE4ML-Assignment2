"""
Integration Tests - Testing component interactions.

These tests verify that different components work together correctly.
"""

import pytest
import pandas as pd
from pathlib import Path

from ml_core import (
    DataIngestion,
    FeatureEngineer,
    ModelTrainer,
    ModelPredictor,
    PredictionService,
    MLConfig
)


class TestDataPipeline:
    """Integration tests for complete data pipeline."""

    def test_data_ingestion_to_feature_engineering(self, sample_data, tmp_path):
        """Test data flows correctly from ingestion to feature engineering."""
        # Save sample data to temporary file
        data_file = tmp_path / "data.csv"
        sample_data.to_csv(data_file, index=False)

        # Data ingestion
        ingestion = DataIngestion()
        X_train, X_test, y_train, y_test = ingestion.run(source=str(data_file))

        # Feature engineering
        engineer = FeatureEngineer()
        X_train_proc = engineer.fit_transform(X_train, y_train)
        X_test_proc = engineer.transform(X_test)

        # Verify outputs
        assert isinstance(X_train_proc, pd.DataFrame)
        assert isinstance(X_test_proc, pd.DataFrame)
        assert X_train_proc.shape[1] == X_train.shape[1]
        assert X_test_proc.shape[1] == X_test.shape[1]


class TestTrainingPipeline:
    """Integration tests for complete training pipeline."""

    def test_full_training_pipeline(self, sample_data, tmp_path):
        """Test complete pipeline from data to trained model."""
        # Save sample data
        data_file = tmp_path / "data.csv"
        sample_data.to_csv(data_file, index=False)

        # Step 1: Data Ingestion
        ingestion = DataIngestion()
        X_train, X_test, y_train, y_test = ingestion.run(source=str(data_file))

        # Step 2: Feature Engineering
        engineer = FeatureEngineer()
        X_train_proc = engineer.fit_transform(X_train, y_train)
        X_test_proc = engineer.transform(X_test)

        # Step 3: Model Training
        trainer = ModelTrainer()
        trainer.train(X_train_proc, y_train)

        # Step 4: Evaluation
        metrics = trainer.evaluate(X_test_proc, y_test)

        # Verify pipeline worked
        assert trainer._is_trained
        assert 'accuracy' in metrics
        # Lower threshold for small random datasets (100 samples)
        assert metrics['accuracy'] > 0.4  # Reasonable for small samples

    def test_save_and_load_artifacts(self, sample_features, sample_target, tmp_path):
        """Test saving and loading model artifacts."""
        from sklearn.model_selection import train_test_split

        X_train, X_test, y_train, y_test = train_test_split(
            sample_features, sample_target, test_size=0.2, random_state=42
        )

        # Train and save
        engineer = FeatureEngineer()
        X_train_proc = engineer.fit_transform(X_train, y_train)

        trainer = ModelTrainer()
        trainer.train(X_train_proc, y_train)

        model_path = tmp_path / "model.pkl"
        scaler_path = tmp_path / "scaler.pkl"

        trainer.save_model(model_path)
        engineer.save_scaler(scaler_path)

        # Verify files exist
        assert model_path.exists()
        assert scaler_path.exists()

        # Load and verify
        new_trainer = ModelTrainer()
        new_trainer.load_model(model_path)

        assert new_trainer._is_trained
        assert new_trainer.model is not None


class TestInferencePipeline:
    """Integration tests for inference pipeline."""

    def test_prediction_service_initialization(self, trained_model_artifacts):
        """Test prediction service initializes correctly."""
        service = PredictionService(
            model_path=trained_model_artifacts['model_path'],
            scaler_path=trained_model_artifacts['scaler_path']
        )

        health = service.health_check()
        assert health['status'] == 'ready'

    def test_end_to_end_prediction(self, sample_data, tmp_path):
        """Test complete end-to-end prediction pipeline."""
        # Save data
        data_file = tmp_path / "data.csv"
        sample_data.to_csv(data_file, index=False)

        # Train model
        ingestion = DataIngestion()
        X_train, X_test, y_train, y_test = ingestion.run(source=str(data_file))

        engineer = FeatureEngineer()
        X_train_proc = engineer.fit_transform(X_train, y_train)

        trainer = ModelTrainer()
        trainer.train(X_train_proc, y_train)

        # Save artifacts
        model_path = tmp_path / "model.pkl"
        scaler_path = tmp_path / "scaler.pkl"

        trainer.save_model(model_path)
        engineer.save_scaler(scaler_path)

        # Make prediction using service
        service = PredictionService(model_path, scaler_path)

        # Test single prediction
        sample_input = X_test.iloc[0:1].to_dict('records')[0]
        result = service.predict(sample_input)

        assert 'predictions' in result
        assert len(result['predictions']) == 1
        assert result['predictions'][0] in [0, 1]

    def test_batch_prediction(self, trained_model_artifacts, sample_features):
        """Test batch prediction works correctly."""
        service = PredictionService(
            model_path=trained_model_artifacts['model_path'],
            scaler_path=trained_model_artifacts['scaler_path']
        )

        # Batch of 5 samples
        batch_data = sample_features.head(5).to_dict('records')
        result = service.predict(batch_data)

        assert 'predictions' in result
        assert len(result['predictions']) == 5
        assert all(p in [0, 1] for p in result['predictions'])


class TestConfigIntegration:
    """Integration tests for configuration system."""

    def test_config_propagates_through_pipeline(self, sample_data, tmp_path):
        """Test that configuration works across all components."""
        # Create custom config
        config = MLConfig()
        config.data.test_size = 0.3
        config.features.scaler_type = 'minmax'
        config.model.hyperparameters['n_estimators'] = 50

        # Save data
        data_file = tmp_path / "data.csv"
        sample_data.to_csv(data_file, index=False)

        # Use config in pipeline
        ingestion = DataIngestion(config.data)
        X_train, X_test, y_train, y_test = ingestion.run(source=str(data_file))

        # Check test size
        total_samples = len(X_train) + len(X_test)
        test_ratio = len(X_test) / total_samples
        assert abs(test_ratio - 0.3) < 0.05

        # Feature engineering with config
        engineer = FeatureEngineer(config.features)
        X_train_proc = engineer.fit_transform(X_train, y_train)

        assert engineer.scaler.scaler_type == 'minmax'

        # Model training with config
        trainer = ModelTrainer(config.model)
        trainer.train(X_train_proc, y_train)

        assert trainer.model.n_estimators == 50


class TestErrorHandling:
    """Integration tests for error handling across components."""

    def test_pipeline_handles_invalid_data(self):
        """Test pipeline gracefully handles invalid data."""
        from ml_core import DataValidator, DataConfig

        invalid_df = pd.DataFrame({
            'Glucose': [120],
            # Missing required columns
        })

        config = DataConfig()
        validator = DataValidator(config)

        with pytest.raises(ValueError):
            validator.validate_dataframe(invalid_df)

    def test_prediction_service_handles_missing_files(self):
        """Test prediction service fails gracefully with missing files."""
        with pytest.raises(FileNotFoundError):
            PredictionService(
                model_path=Path("nonexistent_model.pkl"),
                scaler_path=Path("nonexistent_scaler.pkl")
            )

    def test_predictor_validates_input(self, trained_model_artifacts):
        """Test predictor validates input data."""
        from ml_core import ModelPredictor

        predictor = ModelPredictor()
        predictor.load_all(
            trained_model_artifacts['model_path'],
            trained_model_artifacts['scaler_path']
        )

        # Missing required features
        invalid_input = {'Glucose': 120}

        with pytest.raises(ValueError):
            predictor.predict(invalid_input)
