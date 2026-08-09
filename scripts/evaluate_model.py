"""
evaluate_model.py

Refactored evaluation script using the modular ml_core package.
This script loads the trained model and evaluates it on the saved test data.
"""

import sys
from pathlib import Path

# Add parent directory to path to import ml_core
sys.path.insert(0, str(Path(__file__).parent.parent))

from ml_core import ModelTrainer, MLConfig  # noqa: E402


def evaluate(config=None):
    """
    Evaluate the trained model on the saved test data.

    This function:
    1. Loads the trained model
    2. Loads the saved test data
    3. Evaluates performance with comprehensive metrics

    Args:
        config: MLConfig instance (uses default if not provided)
    """
    # Use default config if not provided
    if config is None:
        config = MLConfig()

    print("\n" + "=" * 60)
    print("MODEL EVALUATION")
    print("=" * 60)

    # Initialize trainer (will be used to load model)
    trainer = ModelTrainer(config.model)

    # Load the trained model
    print(f"\nLoading model from: {config.model.model_save_path}")
    trainer.load_model()

    # Load the test data
    print(f"Loading test data from: {config.model.test_data_save_path}")
    X_test, y_test = ModelTrainer.load_test_data(config.model.test_data_save_path)

    print(f"\nTest set size: {len(X_test)} samples")
    print(f"Features: {X_test.columns.tolist()}")

    # Evaluate the model
    print("\n" + "=" * 60)
    print("EVALUATION RESULTS")
    print("=" * 60 + "\n")

    metrics = trainer.evaluate(X_test, y_test, "test")

    # Print summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"Accuracy:  {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall:    {metrics['recall']:.4f}")
    print(f"F1-Score:  {metrics['f1_score']:.4f}")
    print("=" * 60 + "\n")

    return metrics


if __name__ == "__main__":
    evaluate()
