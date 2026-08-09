"""
Data ingestion module for the ML pipeline.

This module handles data loading, validation, and splitting using OOP principles.
Supports multiple data sources and provides comprehensive error handling.
"""

import pandas as pd
from pathlib import Path
from typing import Tuple, Optional, Union
from sklearn.model_selection import train_test_split

from .config import DataConfig
from .utils import MLLogger


class DataValidator:
    """Validates data quality and integrity."""

    def __init__(self, config: DataConfig):
        """
        Initialize data validator.

        Args:
            config: Data configuration
        """
        self.config = config
        self.logger = MLLogger.get_logger(__name__)

    def validate_dataframe(self, df: pd.DataFrame) -> bool:
        """
        Validate dataframe structure and content.

        Args:
            df: DataFrame to validate

        Returns:
            True if valid

        Raises:
            ValueError: If validation fails
        """
        # Check if DataFrame is empty
        if df.empty:
            raise ValueError("DataFrame is empty")

        # Check if required columns exist
        expected_cols = set(self.config.column_names)
        actual_cols = set(df.columns)

        if expected_cols != actual_cols:
            missing = expected_cols - actual_cols
            extra = actual_cols - expected_cols
            error_msg = []
            if missing:
                error_msg.append(f"Missing columns: {missing}")
            if extra:
                error_msg.append(f"Extra columns: {extra}")
            raise ValueError(". ".join(error_msg))

        # Redundant check for target column (should already be caught above)
        # Kept for explicit validation
        if self.config.target_column not in df.columns:
            raise ValueError(f"Target column '{self.config.target_column}' not found in DataFrame")

        # Log data statistics
        self.logger.info(f"Data validation passed: {len(df)} rows, {len(df.columns)} columns")
        self.logger.info(f"Target distribution: \n{df[self.config.target_column].value_counts()}")

        return True

    def check_missing_values(self, df: pd.DataFrame) -> None:
        """
        Check and report missing values.

        Args:
            df: DataFrame to check
        """
        missing_count = df.isnull().sum()
        if missing_count.any():
            self.logger.warning("Missing values detected:")
            for col, count in missing_count[missing_count > 0].items():
                percentage = (count / len(df)) * 100
                self.logger.warning(f"  {col}: {count} ({percentage:.2f}%)")
        else:
            self.logger.info("No missing values detected")


class DataLoader:
    """Handles data loading from various sources."""

    def __init__(self, config: DataConfig):
        """
        Initialize data loader.

        Args:
            config: Data configuration
        """
        self.config = config
        self.logger = MLLogger.get_logger(__name__)
        self.validator = DataValidator(config)

    def load_from_url(self, url: Optional[str] = None) -> pd.DataFrame:
        """
        Load data from URL.

        Args:
            url: Data URL (uses config default if not provided)

        Returns:
            Loaded DataFrame

        Raises:
            Exception: If loading fails
        """
        url = url or self.config.data_url
        self.logger.info(f"Loading data from URL: {url}")

        try:
            df = pd.read_csv(url, names=self.config.column_names)
            self.logger.info(f"Successfully loaded {len(df)} records")
            return df
        except Exception as e:
            self.logger.error(f"Failed to load data from URL: {e}")
            raise

    def load_from_file(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load data from local file.

        Args:
            file_path: Path to CSV file

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If file doesn't exist
            Exception: If loading fails
        """
        file_path = Path(file_path)
        self.logger.info(f"Loading data from file: {file_path}")

        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")

        try:
            df = pd.read_csv(file_path)
            self.logger.info(f"Successfully loaded {len(df)} records from file")
            return df
        except Exception as e:
            self.logger.error(f"Failed to load data from file: {e}")
            raise

    def load_and_validate(self, source: Optional[str] = None) -> pd.DataFrame:
        """
        Load and validate data from source.

        Args:
            source: Data source (URL or file path). Uses config default if not provided.

        Returns:
            Validated DataFrame
        """
        # Determine if source is URL or file path
        if source is None:
            df = self.load_from_url()
        elif source.startswith(("http://", "https://")):
            df = self.load_from_url(source)
        else:
            df = self.load_from_file(source)

        # Validate data
        self.validator.validate_dataframe(df)
        self.validator.check_missing_values(df)

        return df


class DataSplitter:
    """Handles train-test splitting with various strategies."""

    def __init__(self, config: DataConfig):
        """
        Initialize data splitter.

        Args:
            config: Data configuration
        """
        self.config = config
        self.logger = MLLogger.get_logger(__name__)

    def split_data(
        self, df: pd.DataFrame, stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Split data into train and test sets.

        Args:
            df: DataFrame to split
            stratify: Whether to use stratified splitting based on target

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.logger.info("Splitting data into train and test sets")

        # Separate features and target
        X = df.drop(columns=[self.config.target_column])
        y = df[self.config.target_column]

        # Perform split
        stratify_col = y if stratify else None

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=self.config.test_size,
            random_state=self.config.random_state,
            stratify=stratify_col,
        )

        self.logger.info(f"Train set: {len(X_train)} samples")
        self.logger.info(f"Test set: {len(X_test)} samples")
        self.logger.info(f"Train target distribution: \n{y_train.value_counts()}")
        self.logger.info(f"Test target distribution: \n{y_test.value_counts()}")

        return X_train, X_test, y_train, y_test


class DataIngestion:
    """
    Main data ingestion class that orchestrates loading, validation, and splitting.

    This class follows the Facade pattern to provide a simple interface
    for the entire data ingestion process.
    """

    def __init__(self, config: Optional[DataConfig] = None):
        """
        Initialize data ingestion pipeline.

        Args:
            config: Data configuration (uses default if not provided)
        """
        from .config import default_config

        self.config = config or default_config.data
        self.logger = MLLogger.get_logger(__name__)

        # Initialize components
        self.loader = DataLoader(self.config)
        self.splitter = DataSplitter(self.config)

    def run(
        self, source: Optional[str] = None, stratify: bool = True
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Run the complete data ingestion pipeline.

        Args:
            source: Data source (URL or file path)
            stratify: Whether to use stratified splitting

        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        self.logger.info("=" * 60)
        self.logger.info("Starting Data Ingestion Pipeline")
        self.logger.info("=" * 60)

        # Load and validate data
        df = self.loader.load_and_validate(source)

        # Split data
        X_train, X_test, y_train, y_test = self.splitter.split_data(df, stratify)

        self.logger.info("=" * 60)
        self.logger.info("Data Ingestion Pipeline Completed")
        self.logger.info("=" * 60)

        return X_train, X_test, y_train, y_test
