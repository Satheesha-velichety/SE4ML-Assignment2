"""
train_model.py

Refactored training script using the modular ml_core package.
This script orchestrates data ingestion, feature engineering, and model training.
"""

import sys
from pathlib import Path

# Add parent directory to path to import ml_core
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_core import DataIngestion, FeatureEngineer, ModelTrainer, MLConfig  # noqa: E402


def train_and_save(config=None):
    """
    Train and save model using the modular ML pipeline.

    This function:
    1. Loads and validates data
    2. Splits data into train/test sets
    3. Applies feature engineering (preprocessing and scaling)
    4. Trains the model
    5. Evaluates on test set
    6. Saves the model, scaler, and test data

    Args:
        config: MLConfig instance (uses default if not provided)
    """
    # Use default config if not provided
    if config is None:
        config = MLConfig()

    # Step 1: Data Ingestion
    print("\n" + "=" * 60)
    print("STEP 1: DATA INGESTION")
    print("=" * 60)

    data_ingestion = DataIngestion(config.data)
    X_train, X_test, y_train, y_test = data_ingestion.run()

    # Step 2: Feature Engineering
    print("\n" + "=" * 60)
    print("STEP 2: FEATURE ENGINEERING")
    print("=" * 60)

    feature_engineer = FeatureEngineer(config.features)
    X_train_processed = feature_engineer.fit_transform(X_train, y_train)
    X_test_processed = feature_engineer.transform(X_test)

    # Save the scaler for inference
    feature_engineer.save_scaler(config.model.scaler_save_path)

    # Step 3: Model Training
    print("\n" + "=" * 60)
    print("STEP 3: MODEL TRAINING")
    print("=" * 60)

    trainer = ModelTrainer(config.model)
    trainer.train(X_train_processed, y_train, X_test_processed, y_test)

    # Step 4: Final Evaluation on Test Set
    print("\n" + "=" * 60)
    print("STEP 4: FINAL EVALUATION")
    print("=" * 60)

    test_metrics = trainer.evaluate(X_test_processed, y_test, "test")

    # Step 5: Save Model and Test Data
    print("\n" + "=" * 60)
    print("STEP 5: SAVING ARTIFACTS")
    print("=" * 60)

    trainer.save_model()
    trainer.save_test_data(X_test_processed, y_test)

    # Step 6: Feature Importance (if available)
    try:
        _ = trainer.get_feature_importance(X_train.columns.tolist())
    except AttributeError:
        print("Model does not support feature importance")

    print("\n" + "=" * 60)
    print("TRAINING PIPELINE COMPLETED SUCCESSFULLY")
    print("=" * 60)
    print(f"\nModel saved to: {config.model.model_save_path}")
    print(f"Scaler saved to: {config.model.scaler_save_path}")
    print(f"Test data saved to: {config.model.test_data_save_path}")
    print(f"\nFinal Test Accuracy: {test_metrics['accuracy']:.4f}")


if __name__ == "__main__":
    train_and_save()
