"""
Configuration management for the ML pipeline.

This module centralizes all configuration settings using dataclasses
for type safety and easy validation.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Any


@dataclass
class DataConfig:
    """Configuration for data ingestion."""

    data_url: str = (
        "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    )
    column_names: list = field(
        default_factory=lambda: [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
            "Outcome",
        ]
    )
    target_column: str = "Outcome"
    test_size: float = 0.2
    random_state: int = 42


@dataclass
class FeatureConfig:
    """Configuration for feature engineering."""

    features_to_scale: list = field(
        default_factory=lambda: [
            "Pregnancies",
            "Glucose",
            "BloodPressure",
            "SkinThickness",
            "Insulin",
            "BMI",
            "DiabetesPedigreeFunction",
            "Age",
        ]
    )
    scaler_type: str = "standard"  # 'standard', 'minmax', or 'robust'
    handle_missing: bool = True
    fill_strategy: str = "median"  # 'mean', 'median', or 'zero'


@dataclass
class ModelConfig:
    """Configuration for model training."""

    model_type: str = "random_forest"  # Extensible for future models
    hyperparameters: Dict[str, Any] = field(
        default_factory=lambda: {
            "n_estimators": 100,
            "random_state": 42,
            "max_depth": None,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
        }
    )
    model_save_path: Path = Path("models/diabetes_model.pkl")
    scaler_save_path: Path = Path("models/scaler.pkl")
    test_data_save_path: Path = Path("models/test_data.pkl")

    def __post_init__(self):
        """Ensure model directory exists."""
        self.model_save_path.parent.mkdir(parents=True, exist_ok=True)


@dataclass
class InferenceConfig:
    """Configuration for model inference."""

    model_path: Path = Path("models/diabetes_model.pkl")
    scaler_path: Path = Path("models/scaler.pkl")
    batch_size: int = 32
    return_probabilities: bool = True


@dataclass
class MLConfig:
    """Master configuration class combining all configs."""

    data: DataConfig = field(default_factory=DataConfig)
    features: FeatureConfig = field(default_factory=FeatureConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    # General settings
    log_level: str = "INFO"
    verbose: bool = True

    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> "MLConfig":
        """Create configuration from dictionary."""
        return cls(
            data=DataConfig(**config_dict.get("data", {})),
            features=FeatureConfig(**config_dict.get("features", {})),
            model=ModelConfig(**config_dict.get("model", {})),
            inference=InferenceConfig(**config_dict.get("inference", {})),
            log_level=config_dict.get("log_level", "INFO"),
            verbose=config_dict.get("verbose", True),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Convert configuration to dictionary."""
        return {
            "data": self.data.__dict__,
            "features": self.features.__dict__,
            "model": self.model.__dict__,
            "inference": self.inference.__dict__,
            "log_level": self.log_level,
            "verbose": self.verbose,
        }


# Default configuration instance
default_config = MLConfig()
