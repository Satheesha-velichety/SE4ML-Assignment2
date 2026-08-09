"""
Data Quality Metrics Module (Task 8b).

This module implements various data quality metrics including:
- Schema validation
- Missing value checks
- Data drift detection
- Distributional statistics
"""

import pandas as pd
from typing import Dict, Any, Optional
from scipy import stats

from .config import DataConfig
from .utils import MLLogger


class DataQualityMetrics:
    """
    Comprehensive data quality metrics calculator.

    Computes various metrics to assess data quality including:
    - Schema validation metrics
    - Completeness metrics
    - Consistency metrics
    - Distribution metrics
    - Drift detection metrics
    """

    def __init__(self, config: Optional[DataConfig] = None):
        """
        Initialize data quality metrics calculator.

        Args:
            config: Data configuration
        """
        from .config import default_config

        self.config = config or default_config.data
        self.logger = MLLogger.get_logger(__name__)

    def compute_schema_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute schema validation metrics.

        Args:
            df: DataFrame to validate

        Returns:
            Dictionary of schema metrics
        """
        metrics = {}

        # Expected schema
        expected_columns = set(self.config.column_names)
        actual_columns = set(df.columns)

        # Schema compliance
        metrics["total_expected_columns"] = len(expected_columns)
        metrics["total_actual_columns"] = len(actual_columns)
        metrics["missing_columns"] = list(expected_columns - actual_columns)
        metrics["extra_columns"] = list(actual_columns - expected_columns)
        metrics["schema_match"] = expected_columns == actual_columns

        # Schema compliance score (percentage of expected columns present)
        if len(expected_columns) > 0:
            present_columns = len(expected_columns & actual_columns)
            metrics["schema_compliance_score"] = present_columns / len(expected_columns)
        else:
            metrics["schema_compliance_score"] = 0.0

        # Data types check
        correct_types = 0
        total_checked = 0
        type_issues = []

        for col in df.columns:
            if col in ["Pregnancies", "Age", "Outcome"]:
                # Should be integer
                if pd.api.types.is_integer_dtype(df[col]) or pd.api.types.is_float_dtype(df[col]):
                    correct_types += 1
                else:
                    type_issues.append(f"{col}: expected numeric, got {df[col].dtype}")
                total_checked += 1
            elif col in self.config.column_names:
                # Should be numeric
                if pd.api.types.is_numeric_dtype(df[col]):
                    correct_types += 1
                else:
                    type_issues.append(f"{col}: expected numeric, got {df[col].dtype}")
                total_checked += 1

        metrics["type_compliance_score"] = (
            correct_types / total_checked if total_checked > 0 else 0.0
        )
        metrics["type_issues"] = type_issues

        return metrics

    def compute_completeness_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute data completeness metrics.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary of completeness metrics
        """
        metrics = {}

        # Overall completeness
        total_cells = df.size
        missing_cells = df.isnull().sum().sum()
        metrics["total_cells"] = int(total_cells)
        metrics["missing_cells"] = int(missing_cells)
        metrics["completeness_score"] = (
            (total_cells - missing_cells) / total_cells if total_cells > 0 else 0.0
        )

        # Per-column completeness
        column_completeness = {}
        for col in df.columns:
            missing = df[col].isnull().sum()
            total = len(df[col])
            completeness = (total - missing) / total if total > 0 else 0.0
            column_completeness[col] = {
                "missing_count": int(missing),
                "completeness": float(completeness),
            }

        metrics["column_completeness"] = column_completeness

        # Rows with missing values
        rows_with_missing = df.isnull().any(axis=1).sum()
        metrics["rows_with_missing"] = int(rows_with_missing)
        metrics["rows_complete"] = int(len(df) - rows_with_missing)
        metrics["row_completeness_score"] = (
            (len(df) - rows_with_missing) / len(df) if len(df) > 0 else 0.0
        )

        return metrics

    def compute_consistency_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute data consistency metrics.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary of consistency metrics
        """
        metrics = {}

        # Duplicate rows
        duplicate_count = df.duplicated().sum()
        metrics["duplicate_rows"] = int(duplicate_count)
        metrics["unique_rows"] = int(len(df) - duplicate_count)
        metrics["uniqueness_score"] = (len(df) - duplicate_count) / len(df) if len(df) > 0 else 0.0

        # Value range validation
        range_violations = {}

        # Define expected ranges
        expected_ranges = {
            "Pregnancies": (0, 20),
            "Glucose": (0, 300),
            "BloodPressure": (0, 200),
            "SkinThickness": (0, 100),
            "Insulin": (0, 1000),
            "BMI": (0, 70),
            "DiabetesPedigreeFunction": (0, 3),
            "Age": (0, 120),
            "Outcome": (0, 1),
        }

        for col, (min_val, max_val) in expected_ranges.items():
            if col in df.columns:
                violations = ((df[col] < min_val) | (df[col] > max_val)).sum()
                range_violations[col] = int(violations)

        metrics["range_violations"] = range_violations
        metrics["total_range_violations"] = sum(range_violations.values())

        # Negative value check (all should be non-negative)
        negative_counts = {}
        for col in df.columns:
            if col in self.config.column_names:
                neg_count = (df[col] < 0).sum()
                if neg_count > 0:
                    negative_counts[col] = int(neg_count)

        metrics["negative_value_counts"] = negative_counts
        metrics["total_negative_values"] = sum(negative_counts.values())

        return metrics

    def compute_distribution_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute data distribution metrics.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary of distribution metrics
        """
        metrics = {}

        # Target distribution (if present)
        if self.config.target_column in df.columns:
            target_dist = df[self.config.target_column].value_counts(normalize=True).to_dict()
            metrics["target_distribution"] = {str(k): float(v) for k, v in target_dist.items()}

            # Class balance
            target_counts = df[self.config.target_column].value_counts()
            if len(target_counts) == 2:
                majority_class = target_counts.max()
                minority_class = target_counts.min()
                metrics["class_balance_ratio"] = float(minority_class / majority_class)
            else:
                metrics["class_balance_ratio"] = None

        # Feature distributions
        feature_stats = {}
        feature_cols = [col for col in df.columns if col != self.config.target_column]

        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                col_stats = {
                    "mean": float(df[col].mean()),
                    "std": float(df[col].std()),
                    "min": float(df[col].min()),
                    "max": float(df[col].max()),
                    "median": float(df[col].median()),
                    "q25": float(df[col].quantile(0.25)),
                    "q75": float(df[col].quantile(0.75)),
                    "skewness": float(df[col].skew()),
                    "kurtosis": float(df[col].kurtosis()),
                }
                feature_stats[col] = col_stats

        metrics["feature_statistics"] = feature_stats

        # Variance check (zero variance features)
        zero_variance_features = []
        for col in feature_cols:
            if pd.api.types.is_numeric_dtype(df[col]):
                if df[col].var() == 0:
                    zero_variance_features.append(col)

        metrics["zero_variance_features"] = zero_variance_features

        return metrics

    def detect_data_drift(
        self, reference_df: pd.DataFrame, current_df: pd.DataFrame, threshold: float = 0.05
    ) -> Dict[str, Any]:
        """
        Detect data drift between reference and current datasets.

        Uses Kolmogorov-Smirnov test for continuous features.

        Args:
            reference_df: Reference (training) data
            current_df: Current (production) data
            threshold: P-value threshold for drift detection

        Returns:
            Dictionary containing drift metrics
        """
        metrics = {}

        feature_cols = [col for col in reference_df.columns if col != self.config.target_column]

        drift_detected = {}
        p_values = {}
        statistics = {}

        for col in feature_cols:
            if col in current_df.columns and pd.api.types.is_numeric_dtype(reference_df[col]):
                # Kolmogorov-Smirnov test
                ref_data = reference_df[col].dropna()
                curr_data = current_df[col].dropna()

                if len(ref_data) > 0 and len(curr_data) > 0:
                    ks_statistic, p_value = stats.ks_2samp(ref_data, curr_data)

                    p_values[col] = float(p_value)
                    statistics[col] = float(ks_statistic)
                    drift_detected[col] = p_value < threshold

        metrics["p_values"] = p_values
        metrics["ks_statistics"] = statistics
        metrics["drift_detected"] = drift_detected
        metrics["features_with_drift"] = [col for col, drifted in drift_detected.items() if drifted]
        metrics["drift_percentage"] = (
            sum(drift_detected.values()) / len(drift_detected) * 100
            if len(drift_detected) > 0
            else 0.0
        )

        # Mean shift detection
        mean_shifts = {}
        for col in feature_cols:
            if col in current_df.columns and pd.api.types.is_numeric_dtype(reference_df[col]):
                ref_mean = reference_df[col].mean()
                curr_mean = current_df[col].mean()
                shift_percentage = (
                    ((curr_mean - ref_mean) / ref_mean * 100) if ref_mean != 0 else 0.0
                )
                mean_shifts[col] = float(shift_percentage)

        metrics["mean_shifts_percentage"] = mean_shifts

        return metrics

    def compute_all_metrics(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Compute all data quality metrics.

        Args:
            df: DataFrame to analyze

        Returns:
            Dictionary containing all metrics
        """
        self.logger.info("Computing comprehensive data quality metrics")

        all_metrics = {}

        # Schema metrics
        all_metrics["schema"] = self.compute_schema_metrics(df)

        # Completeness metrics
        all_metrics["completeness"] = self.compute_completeness_metrics(df)

        # Consistency metrics
        all_metrics["consistency"] = self.compute_consistency_metrics(df)

        # Distribution metrics
        all_metrics["distribution"] = self.compute_distribution_metrics(df)

        return all_metrics

    def log_metrics_summary(self, metrics: Dict[str, Any]) -> None:
        """
        Log a summary of data quality metrics.

        Args:
            metrics: Dictionary of metrics to log
        """
        self.logger.info("=" * 60)
        self.logger.info("DATA QUALITY METRICS SUMMARY")
        self.logger.info("=" * 60)

        # Schema metrics
        if "schema" in metrics:
            schema = metrics["schema"]
            self.logger.info("\nSchema Validation:")
            self.logger.info(f"  Compliance Score: {schema['schema_compliance_score']:.2%}")
            if schema["missing_columns"]:
                self.logger.info(f"  Missing Columns: {schema['missing_columns']}")
            if schema["extra_columns"]:
                self.logger.info(f"  Extra Columns: {schema['extra_columns']}")

        # Completeness metrics
        if "completeness" in metrics:
            completeness = metrics["completeness"]
            self.logger.info("\nCompleteness:")
            self.logger.info(f"  Overall Score: {completeness['completeness_score']:.2%}")
            self.logger.info(f"  Missing Cells: {completeness['missing_cells']}")
            total_rows = completeness["rows_complete"] + completeness["rows_with_missing"]
            self.logger.info(f"  Complete Rows: {completeness['rows_complete']}/{total_rows}")

        # Consistency metrics
        if "consistency" in metrics:
            consistency = metrics["consistency"]
            self.logger.info("\nConsistency:")
            self.logger.info(f"  Uniqueness Score: {consistency['uniqueness_score']:.2%}")
            self.logger.info(f"  Duplicate Rows: {consistency['duplicate_rows']}")
            self.logger.info(f"  Range Violations: {consistency['total_range_violations']}")
            self.logger.info(f"  Negative Values: {consistency['total_negative_values']}")

        # Distribution metrics
        if "distribution" in metrics:
            distribution = metrics["distribution"]
            if "target_distribution" in distribution:
                self.logger.info("\nTarget Distribution:")
                for cls, prop in distribution["target_distribution"].items():
                    self.logger.info(f"  Class {cls}: {prop:.2%}")
            if distribution.get("zero_variance_features"):
                self.logger.info(
                    f"\nZero Variance Features: {distribution['zero_variance_features']}"
                )

        self.logger.info("=" * 60)


def evaluate_data_quality(df: pd.DataFrame, config: Optional[DataConfig] = None) -> Dict[str, Any]:
    """
    Convenience function to evaluate data quality with all metrics.

    Args:
        df: DataFrame to evaluate
        config: Data configuration

    Returns:
        Dictionary of all quality metrics
    """
    calculator = DataQualityMetrics(config)
    metrics = calculator.compute_all_metrics(df)
    calculator.log_metrics_summary(metrics)

    return metrics
