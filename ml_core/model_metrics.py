"""
Model Quality Metrics Module (Task 8a).

This module implements various model quality metrics including:
- Standard classification metrics (accuracy, F1, precision, recall)
- Calibration metrics
- Confidence metrics
- Fairness metrics (if applicable)
"""

import numpy as np
import pandas as pd
from typing import Dict, Any, Optional
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    log_loss,
    confusion_matrix,
    brier_score_loss,
)
from sklearn.calibration import calibration_curve

from .utils import MLLogger


class ModelQualityMetrics:
    """
    Comprehensive model quality metrics calculator.

    Computes various metrics to assess model performance including:
    - Basic classification metrics
    - Calibration metrics
    - Confidence metrics
    """

    def __init__(self):
        """Initialize model quality metrics calculator."""
        self.logger = MLLogger.get_logger(__name__)

    def compute_classification_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """
        Compute standard classification metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)

        Returns:
            Dictionary of metrics
        """
        metrics = {}

        # Basic metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        metrics["f1_score"] = f1_score(y_true, y_pred, average="weighted", zero_division=0)

        # Per-class metrics
        metrics["precision_class_0"] = precision_score(y_true, y_pred, pos_label=0, zero_division=0)
        metrics["precision_class_1"] = precision_score(y_true, y_pred, pos_label=1, zero_division=0)
        metrics["recall_class_0"] = recall_score(y_true, y_pred, pos_label=0, zero_division=0)
        metrics["recall_class_1"] = recall_score(y_true, y_pred, pos_label=1, zero_division=0)
        metrics["f1_class_0"] = f1_score(y_true, y_pred, pos_label=0, zero_division=0)
        metrics["f1_class_1"] = f1_score(y_true, y_pred, pos_label=1, zero_division=0)

        # Confusion matrix metrics
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        metrics["true_negatives"] = float(tn)
        metrics["false_positives"] = float(fp)
        metrics["false_negatives"] = float(fn)
        metrics["true_positives"] = float(tp)

        # Derived metrics
        metrics["specificity"] = tn / (tn + fp) if (tn + fp) > 0 else 0.0
        metrics["sensitivity"] = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        metrics["false_positive_rate"] = fp / (fp + tn) if (fp + tn) > 0 else 0.0

        # Metrics requiring probabilities
        if y_prob is not None:
            try:
                # AUC-ROC
                if len(y_prob.shape) > 1:
                    # Multi-class probabilities
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob[:, 1])
                else:
                    metrics["roc_auc"] = roc_auc_score(y_true, y_prob)

                # Log loss
                metrics["log_loss"] = log_loss(y_true, y_prob)

            except Exception as e:
                self.logger.warning(f"Could not compute probability-based metrics: {e}")

        return metrics

    def compute_calibration_metrics(
        self, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10
    ) -> Dict[str, Any]:
        """
        Compute calibration metrics.

        Calibration measures how well predicted probabilities match actual frequencies.
        Well-calibrated models have predicted probabilities that match true probabilities.

        Args:
            y_true: True labels
            y_prob: Predicted probabilities for positive class
            n_bins: Number of bins for calibration curve

        Returns:
            Dictionary containing calibration metrics
        """
        metrics = {}

        try:
            # Brier score (lower is better, measures calibration quality)
            # Perfect calibration = 0, worst = 1
            if len(y_prob.shape) > 1:
                y_prob_pos = y_prob[:, 1]
            else:
                y_prob_pos = y_prob

            metrics["brier_score"] = brier_score_loss(y_true, y_prob_pos)

            # Calibration curve
            fraction_of_positives, mean_predicted_value = calibration_curve(
                y_true, y_prob_pos, n_bins=n_bins, strategy="uniform"
            )

            # Expected Calibration Error (ECE)
            # Average absolute difference between confidence and accuracy
            ece = np.mean(np.abs(fraction_of_positives - mean_predicted_value))
            metrics["expected_calibration_error"] = float(ece)

            # Maximum Calibration Error (MCE)
            mce = np.max(np.abs(fraction_of_positives - mean_predicted_value))
            metrics["maximum_calibration_error"] = float(mce)

            # Store calibration curve data
            metrics["calibration_curve"] = {
                "fraction_of_positives": fraction_of_positives.tolist(),
                "mean_predicted_value": mean_predicted_value.tolist(),
            }

            # Calibration quality assessment
            if ece < 0.05:
                metrics["calibration_quality"] = "excellent"
            elif ece < 0.1:
                metrics["calibration_quality"] = "good"
            elif ece < 0.15:
                metrics["calibration_quality"] = "fair"
            else:
                metrics["calibration_quality"] = "poor"

        except Exception as e:
            self.logger.error(f"Error computing calibration metrics: {e}")
            metrics["brier_score"] = None
            metrics["expected_calibration_error"] = None

        return metrics

    def compute_confidence_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray
    ) -> Dict[str, float]:
        """
        Compute confidence-based metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities

        Returns:
            Dictionary of confidence metrics
        """
        metrics = {}

        # Extract probability of predicted class
        if len(y_prob.shape) > 1:
            pred_confidence = np.max(y_prob, axis=1)
        else:
            pred_confidence = np.maximum(y_prob, 1 - y_prob)

        # Average confidence
        metrics["average_confidence"] = float(np.mean(pred_confidence))

        # Confidence of correct predictions
        correct_mask = y_pred == y_true
        if correct_mask.sum() > 0:
            metrics["average_confidence_correct"] = float(np.mean(pred_confidence[correct_mask]))
        else:
            metrics["average_confidence_correct"] = 0.0

        # Confidence of incorrect predictions
        if (~correct_mask).sum() > 0:
            metrics["average_confidence_incorrect"] = float(np.mean(pred_confidence[~correct_mask]))
        else:
            metrics["average_confidence_incorrect"] = 0.0

        # Confidence separation (higher is better)
        metrics["confidence_separation"] = (
            metrics["average_confidence_correct"] - metrics["average_confidence_incorrect"]
        )

        # Percentage of predictions with high confidence (>0.8)
        high_confidence_mask = pred_confidence > 0.8
        metrics["high_confidence_percentage"] = float(np.mean(high_confidence_mask) * 100)

        # Accuracy on high confidence predictions
        if high_confidence_mask.sum() > 0:
            metrics["accuracy_high_confidence"] = float(
                accuracy_score(y_true[high_confidence_mask], y_pred[high_confidence_mask])
            )
        else:
            metrics["accuracy_high_confidence"] = None

        return metrics

    def compute_all_metrics(
        self, y_true: np.ndarray, y_pred: np.ndarray, y_prob: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """
        Compute all available model quality metrics.

        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities (optional)

        Returns:
            Dictionary containing all metrics
        """
        self.logger.info("Computing comprehensive model quality metrics")

        all_metrics = {}

        # Classification metrics
        all_metrics.update(self.compute_classification_metrics(y_true, y_pred, y_prob))

        # Calibration metrics (if probabilities available)
        if y_prob is not None:
            calibration_metrics = self.compute_calibration_metrics(y_true, y_prob)
            all_metrics.update(calibration_metrics)

            # Confidence metrics
            confidence_metrics = self.compute_confidence_metrics(y_true, y_pred, y_prob)
            all_metrics.update(confidence_metrics)

        return all_metrics

    def log_metrics_summary(self, metrics: Dict[str, Any]) -> None:
        """
        Log a summary of metrics.

        Args:
            metrics: Dictionary of metrics to log
        """
        self.logger.info("=" * 60)
        self.logger.info("MODEL QUALITY METRICS SUMMARY")
        self.logger.info("=" * 60)

        # Classification metrics
        self.logger.info("\nClassification Metrics:")
        self.logger.info(f"  Accuracy:  {metrics.get('accuracy', 0):.4f}")
        self.logger.info(f"  Precision: {metrics.get('precision', 0):.4f}")
        self.logger.info(f"  Recall:    {metrics.get('recall', 0):.4f}")
        self.logger.info(f"  F1-Score:  {metrics.get('f1_score', 0):.4f}")

        if "roc_auc" in metrics:
            self.logger.info(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")

        # Calibration metrics
        if "brier_score" in metrics and metrics["brier_score"] is not None:
            self.logger.info("\nCalibration Metrics:")
            self.logger.info(f"  Brier Score: {metrics['brier_score']:.4f}")
            self.logger.info(f"  ECE:         {metrics['expected_calibration_error']:.4f}")
            self.logger.info(f"  Quality:     {metrics['calibration_quality']}")

        # Confidence metrics
        if "average_confidence" in metrics:
            self.logger.info("\nConfidence Metrics:")
            self.logger.info(f"  Avg Confidence:         {metrics['average_confidence']:.4f}")
            self.logger.info(
                f"  Confidence (Correct):   {metrics['average_confidence_correct']:.4f}"
            )
            self.logger.info(
                f"  Confidence (Incorrect): {metrics['average_confidence_incorrect']:.4f}"
            )
            self.logger.info(f"  Confidence Separation:  {metrics['confidence_separation']:.4f}")

        self.logger.info("=" * 60)


def evaluate_model_quality(model, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, Any]:
    """
    Convenience function to evaluate model quality with all metrics.

    Args:
        model: Trained model
        X_test: Test features
        y_test: Test labels

    Returns:
        Dictionary of all quality metrics
    """
    # Make predictions
    y_pred = model.predict(X_test)

    # Get probabilities if available
    y_prob = None
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)

    # Compute metrics
    calculator = ModelQualityMetrics()
    metrics = calculator.compute_all_metrics(y_test.values, y_pred, y_prob)

    # Log summary
    calculator.log_metrics_summary(metrics)

    return metrics
