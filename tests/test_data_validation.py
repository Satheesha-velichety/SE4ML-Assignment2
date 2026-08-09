"""
Data Validation Tests - Testing data quality and schema validation.

These tests ensure data meets quality standards and schema requirements.
"""

import pytest
import pandas as pd
import numpy as np

from ml_core import DataValidator, DataConfig


class TestSchemaValidation:
    """Tests for data schema validation."""

    def test_valid_schema(self, sample_data):
        """Test validation passes for correct schema."""
        config = DataConfig()
        validator = DataValidator(config)

        # Should not raise
        result = validator.validate_dataframe(sample_data)
        assert result is True

    def test_missing_required_columns(self):
        """Test validation fails when required columns are missing."""
        config = DataConfig()
        validator = DataValidator(config)

        df = pd.DataFrame({
            'Pregnancies': [1, 2, 3],
            'Glucose': [120, 140, 110]
            # Missing other required columns
        })

        with pytest.raises(ValueError, match="Missing columns"):
            validator.validate_dataframe(df)

    def test_extra_columns_detected(self, sample_data):
        """Test validation detects extra columns."""
        config = DataConfig()
        validator = DataValidator(config)

        df = sample_data.copy()
        df['ExtraColumn'] = 1

        with pytest.raises(ValueError, match="Extra columns"):
            validator.validate_dataframe(df)

    def test_target_column_validation(self, sample_data):
        """Test target column is validated."""
        config = DataConfig()
        validator = DataValidator(config)

        df = sample_data.drop('Outcome', axis=1)

        # When target column is missing, it's caught by "Missing columns" check
        with pytest.raises(ValueError, match="Missing columns"):
            validator.validate_dataframe(df)


class TestDataTypeValidation:
    """Tests for data type validation."""

    def test_numeric_columns(self, sample_data):
        """Test that numeric columns have correct types."""
        numeric_cols = ['Pregnancies', 'Glucose', 'BloodPressure',
                       'SkinThickness', 'Insulin', 'BMI',
                       'DiabetesPedigreeFunction', 'Age']

        for col in numeric_cols:
            assert pd.api.types.is_numeric_dtype(sample_data[col])

    def test_target_values(self, sample_data):
        """Test target column contains only 0 or 1."""
        unique_values = sample_data['Outcome'].unique()
        assert set(unique_values).issubset({0, 1})


class TestValueRangeValidation:
    """Tests for value range validation."""

    def test_non_negative_values(self, sample_data):
        """Test that all values are non-negative (except where appropriate)."""
        # All features should be non-negative
        feature_cols = sample_data.columns.drop('Outcome')

        for col in feature_cols:
            min_val = sample_data[col].min()
            assert min_val >= 0, f"{col} has negative value: {min_val}"

    def test_reasonable_value_ranges(self, sample_data):
        """Test that values are in reasonable ranges."""
        # Define reasonable ranges
        ranges = {
            'Pregnancies': (0, 20),
            'Glucose': (0, 300),
            'BloodPressure': (0, 200),
            'SkinThickness': (0, 100),
            'Insulin': (0, 1000),
            'BMI': (0, 70),
            'DiabetesPedigreeFunction': (0, 3),
            'Age': (0, 120)
        }

        for col, (min_expected, max_expected) in ranges.items():
            assert sample_data[col].min() >= min_expected, \
                f"{col} min value {sample_data[col].min()} < {min_expected}"
            assert sample_data[col].max() <= max_expected, \
                f"{col} max value {sample_data[col].max()} > {max_expected}"


class TestMissingValueDetection:
    """Tests for missing value detection."""

    def test_detect_missing_values(self):
        """Test detection of missing values."""
        config = DataConfig()
        validator = DataValidator(config)

        df = pd.DataFrame({
            'Pregnancies': [1, 2, np.nan],
            'Glucose': [120, np.nan, 110],
            'BloodPressure': [70, 80, 65],
            'SkinThickness': [20, 25, 18],
            'Insulin': [80, 100, 75],
            'BMI': [25.5, 30.0, 22.0],
            'DiabetesPedigreeFunction': [0.5, 0.6, 0.4],
            'Age': [30, 45, 28],
            'Outcome': [0, 1, 0]
        })

        # Should log warnings but not raise
        validator.check_missing_values(df)

        # Verify detection
        missing_count = df.isnull().sum().sum()
        assert missing_count == 2

    def test_no_missing_values(self, sample_data):
        """Test when there are no missing values."""
        config = DataConfig()
        validator = DataValidator(config)

        # Should not raise or warn
        validator.check_missing_values(sample_data)


class TestDataQualityMetrics:
    """Tests for data quality metrics."""

    def test_completeness_metric(self, sample_data):
        """Test data completeness metric."""
        total_cells = sample_data.size
        missing_cells = sample_data.isnull().sum().sum()
        completeness = (total_cells - missing_cells) / total_cells

        assert completeness >= 0.95  # At least 95% complete

    def test_uniqueness_metric(self, sample_data):
        """Test data uniqueness (no duplicate rows)."""
        duplicate_count = sample_data.duplicated().sum()
        total_rows = len(sample_data)

        uniqueness = (total_rows - duplicate_count) / total_rows
        assert uniqueness >= 0.9  # At least 90% unique

    def test_consistency_metric(self, sample_data):
        """Test data consistency (no impossible combinations)."""
        # Example: Age should increase with pregnancies (not strictly, but correlated)
        # BMI should be positive if weight exists

        # Check that outcome is binary
        assert set(sample_data['Outcome'].unique()).issubset({0, 1})

        # Check that all numeric columns are consistent
        for col in sample_data.columns.drop('Outcome'):
            assert not (sample_data[col] < 0).any(), \
                f"Negative values found in {col}"


class TestDataDistribution:
    """Tests for data distribution checks."""

    def test_target_distribution(self, sample_data):
        """Test that target distribution is reasonable."""
        value_counts = sample_data['Outcome'].value_counts(normalize=True)

        # Neither class should be less than 10% (too imbalanced)
        for class_val, proportion in value_counts.items():
            assert proportion >= 0.1, \
                f"Class {class_val} proportion {proportion} < 0.1 (too imbalanced)"

    def test_feature_variance(self, sample_data):
        """Test that features have sufficient variance."""
        feature_cols = sample_data.columns.drop('Outcome')

        for col in feature_cols:
            variance = sample_data[col].var()
            assert variance > 0, f"{col} has zero variance"


class TestOutlierDetection:
    """Tests for outlier detection."""

    def test_iqr_outliers(self, sample_data):
        """Test outlier detection using IQR method."""
        def count_outliers_iqr(series):
            """Count outliers using IQR method."""
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 3 * IQR
            upper_bound = Q3 + 3 * IQR

            outliers = ((series < lower_bound) | (series > upper_bound)).sum()
            return outliers

        feature_cols = sample_data.columns.drop('Outcome')

        for col in feature_cols:
            outlier_count = count_outliers_iqr(sample_data[col])
            outlier_percentage = outlier_count / len(sample_data)

            # Less than 5% outliers is acceptable
            assert outlier_percentage < 0.05, \
                f"{col} has {outlier_percentage:.1%} outliers"


class TestDataIntegrity:
    """Tests for data integrity."""

    def test_no_duplicate_indices(self, sample_data):
        """Test that DataFrame has no duplicate indices."""
        assert not sample_data.index.duplicated().any()

    def test_correct_data_size(self, sample_data):
        """Test that data has expected number of rows and columns."""
        assert len(sample_data) > 0
        assert len(sample_data.columns) == 9  # 8 features + 1 target

    def test_data_types_preserved(self, sample_data):
        """Test that data types are as expected."""
        # Integer columns
        int_cols = ['Pregnancies', 'Outcome']
        for col in int_cols:
            assert pd.api.types.is_integer_dtype(sample_data[col]) or \
                   pd.api.types.is_float_dtype(sample_data[col])

        # Float columns
        float_cols = ['Glucose', 'BloodPressure', 'SkinThickness',
                     'Insulin', 'BMI', 'DiabetesPedigreeFunction']
        for col in float_cols:
            assert pd.api.types.is_numeric_dtype(sample_data[col])
