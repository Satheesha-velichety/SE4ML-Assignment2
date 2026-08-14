# ML Application Refactoring Guide

## Overview

This document describes the refactored ML application architecture using proper OOP and functional programming principles. The refactoring separates concerns into distinct, modular components following SOLID principles.

---

## Architecture Overview

### Before Refactoring
- **Monolithic scripts** with mixed responsibilities
- **No configuration management** (hard-coded paths)
- **No error handling or logging**
- **No preprocessing pipeline**
- **Tight coupling** between components

### After Refactoring
- **Modular OOP design** with clear separation of concerns
- **Centralized configuration** management
- **Comprehensive error handling** and logging
- **Reusable preprocessing pipeline**
- **Loose coupling** with dependency injection

---

## New Architecture

```
ml_core/                          # Main ML package
├── __init__.py                   # Package exports
├── config.py                     # Configuration management
├── utils.py                      # Logging and utilities
├── data_ingestion.py             # Data loading and validation
├── feature_engineering.py        # Preprocessing and scaling
├── model_training.py             # Model training and evaluation
└── inference.py                  # Model inference

train_model.py                    # Refactored training script
evaluate_model.py                 # Refactored evaluation script
ml_prediction_service.py          # Refactored Flask API
```

---

## Design Principles Applied

### 1. Single Responsibility Principle (SRP)
Each class has one clear purpose:
- `DataLoader`: Only loads data
- `DataValidator`: Only validates data
- `FeatureScaler`: Only scales features
- `ModelTrainer`: Only trains models
- `ModelPredictor`: Only makes predictions

### 2. Open/Closed Principle (OCP)
Components are open for extension but closed for modification:
- `ModelFactory`: Easily add new model types
- `BasePreprocessor`: Extend with new preprocessing strategies
- Configuration-driven behavior

### 3. Dependency Inversion Principle (DIP)
- Components depend on abstractions (interfaces) not concrete implementations
- Abstract `BaseModel` and `BasePreprocessor` classes
- Configuration injection instead of hard-coded values

### 4. Other Best Practices
- **DRY (Don't Repeat Yourself)**: Shared utilities in `utils.py`
- **Type hints**: Better code documentation and IDE support
- **Comprehensive logging**: Track execution flow
- **Error handling**: Graceful failure with meaningful messages

---

## Module Documentation

### 1. Configuration Module (`config.py`)

**Purpose**: Centralized configuration management using dataclasses

**Key Classes**:
- `DataConfig`: Data ingestion settings
- `FeatureConfig`: Feature engineering settings
- `ModelConfig`: Model training settings
- `InferenceConfig`: Inference settings
- `MLConfig`: Master configuration combining all configs

**Example Usage**:
```python
from ml_core import MLConfig

# Use default configuration
config = MLConfig()

# Or customize
config = MLConfig()
config.model.hyperparameters['n_estimators'] = 200
config.features.scaler_type = 'minmax'
```

---

### 2. Data Ingestion Module (`data_ingestion.py`)

**Purpose**: Handle data loading, validation, and splitting

**Key Classes**:
- `DataLoader`: Loads data from URL or file
- `DataValidator`: Validates data structure and quality
- `DataSplitter`: Splits data into train/test sets
- `DataIngestion`: Facade that orchestrates the entire pipeline

**Example Usage**:
```python
from ml_core import DataIngestion, DataConfig

config = DataConfig()
ingestion = DataIngestion(config)
X_train, X_test, y_train, y_test = ingestion.run()
```

**Features**:
- Loads from URL or local file
- Validates column names and data structure
- Checks for missing values
- Stratified train-test splitting
- Comprehensive logging

---

### 3. Feature Engineering Module (`feature_engineering.py`)

**Purpose**: Preprocessing, transformation, and scaling

**Key Classes**:
- `MissingValueHandler`: Handles missing values (mean/median/zero)
- `FeatureScaler`: Scales features (standard/minmax/robust)
- `FeatureEngineer`: Orchestrates all feature engineering steps

**Example Usage**:
```python
from ml_core import FeatureEngineer, FeatureConfig

config = FeatureConfig()
engineer = FeatureEngineer(config)

# Fit on training data
X_train_scaled = engineer.fit_transform(X_train, y_train)

# Transform test data
X_test_scaled = engineer.transform(X_test)

# Save scaler for inference
engineer.save_scaler('models/scaler.pkl')
```

**Features**:
- Multiple scaling strategies (StandardScaler, MinMaxScaler, RobustScaler)
- Missing value handling with multiple strategies
- Consistent preprocessing for train/test/inference
- Scaler persistence for production use

---

### 4. Model Training Module (`model_training.py`)

**Purpose**: Model training, evaluation, and persistence

**Key Classes**:
- `ModelFactory`: Creates model instances (extensible)
- `ModelEvaluator`: Comprehensive model evaluation
- `ModelTrainer`: Complete training pipeline

**Example Usage**:
```python
from ml_core import ModelTrainer, ModelConfig

config = ModelConfig()
trainer = ModelTrainer(config)

# Train model
trainer.train(X_train, y_train, X_val, y_val)

# Evaluate
metrics = trainer.evaluate(X_test, y_test)

# Save model and test data
trainer.save_model()
trainer.save_test_data(X_test, y_test)

# Get feature importance (if supported)
importance = trainer.get_feature_importance(feature_names)
```

**Features**:
- Factory pattern for model creation
- Comprehensive metrics (accuracy, precision, recall, F1)
- Classification report and confusion matrix
- Model and test data persistence
- Feature importance analysis

---

### 5. Inference Module (`inference.py`)

**Purpose**: Model loading and making predictions

**Key Classes**:
- `ModelPredictor`: Handles predictions with preprocessing
- `PredictionService`: High-level service for API integration

**Example Usage**:
```python
from ml_core import PredictionService

# Initialize service
service = PredictionService(
    model_path='models/diabetes_model.pkl',
    scaler_path='models/scaler.pkl'
)

# Make predictions
data = {'Pregnancies': 1, 'Glucose': 120, ...}
result = service.predict(data, return_probabilities=True)

print(result['predictions'])
print(result['probabilities'])
```

**Features**:
- Automatic preprocessing using saved scaler
- Multiple input formats (DataFrame, dict, list)
- Batch and single predictions
- Probability support
- Health check functionality

---

## Updated Scripts

### 1. `train_model.py`

**Refactored to use modular pipeline**:
```python
from ml_core import DataIngestion, FeatureEngineer, ModelTrainer, MLConfig

def train_and_save(config=None):
    config = config or MLConfig()

    # Step 1: Data Ingestion
    data_ingestion = DataIngestion(config.data)
    X_train, X_test, y_train, y_test = data_ingestion.run()

    # Step 2: Feature Engineering
    feature_engineer = FeatureEngineer(config.features)
    X_train_processed = feature_engineer.fit_transform(X_train, y_train)
    X_test_processed = feature_engineer.transform(X_test)
    feature_engineer.save_scaler(config.model.scaler_save_path)

    # Step 3: Model Training
    trainer = ModelTrainer(config.model)
    trainer.train(X_train_processed, y_train, X_test_processed, y_test)

    # Step 4: Save artifacts
    trainer.save_model()
    trainer.save_test_data(X_test_processed, y_test)
```

---

### 2. `evaluate_model.py`

**Refactored to use modular components**:
```python
from ml_core import ModelTrainer, MLConfig

def evaluate(config=None):
    config = config or MLConfig()

    # Load model and test data
    trainer = ModelTrainer(config.model)
    trainer.load_model()
    X_test, y_test = ModelTrainer.load_test_data(config.model.test_data_save_path)

    # Evaluate
    metrics = trainer.evaluate(X_test, y_test, "test")
    return metrics
```

---

### 3. `ml_prediction_service.py`

**Refactored Flask API**:
```python
from ml_core import PredictionService, MLConfig

# Initialize service
prediction_service = PredictionService(
    model_path='models/diabetes_model.pkl',
    scaler_path='models/scaler.pkl'
)

@app.route("/predict", methods=["POST"])
def predict():
    data = request.get_json()
    result = prediction_service.predict(data)
    return jsonify(result)
```

**New Features**:
- `/health`: Health check endpoint
- `/predict`: Prediction endpoint (with automatic preprocessing)
- `/model/info`: Model information endpoint
- Proper error handling and logging

---

## Usage Instructions

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Training

```bash
# Run training pipeline
python train_model.py
```

**This will**:
1. Load and validate data
2. Split into train/test sets
3. Apply feature engineering (preprocessing + scaling)
4. Train the model
5. Evaluate on test set
6. Save model, scaler, and test data to `models/` directory

**Generated artifacts**:
- `models/diabetes_model.pkl`: Trained model
- `models/scaler.pkl`: Fitted scaler for preprocessing
- `models/test_data.pkl`: Test data for evaluation

---

### Evaluation

```bash
# Evaluate trained model
python evaluate_model.py
```

**This will**:
1. Load trained model
2. Load saved test data
3. Generate comprehensive metrics
4. Print classification report and confusion matrix

---

### Inference (API Service)

```bash
# Start Flask prediction service
python ml_prediction_service.py
```

**Endpoints**:

1. **Health Check**
```bash
curl http://localhost:5000/health
```

2. **Get Model Info**
```bash
curl http://localhost:5000/model/info
```

3. **Make Prediction**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 1,
    "Glucose": 120,
    "BloodPressure": 70,
    "SkinThickness": 20,
    "Insulin": 80,
    "BMI": 25.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30
  }'
```

---

## Configuration Customization

### Example: Change Model Type

```python
from ml_core import MLConfig

config = MLConfig()
config.model.model_type = 'logistic_regression'
config.model.hyperparameters = {
    'max_iter': 1000,
    'random_state': 42
}

# Use in training
train_and_save(config)
```

### Example: Change Scaler Type

```python
config = MLConfig()
config.features.scaler_type = 'minmax'
config.features.fill_strategy = 'mean'
```

### Example: Adjust Train/Test Split

```python
config = MLConfig()
config.data.test_size = 0.3
config.data.random_state = 123
```

---

## Benefits of Refactoring

### 1. Maintainability
- Clear separation of concerns
- Easy to locate and fix bugs
- Self-documenting code with type hints

### 2. Extensibility
- Easy to add new models via `ModelFactory`
- Easy to add new preprocessing steps
- Configuration-driven behavior

### 3. Testability
- Each component can be tested independently
- Mock dependencies easily
- Clear input/output contracts

### 4. Reusability
- Components can be reused across projects
- Common utilities in `utils.py`
- Consistent preprocessing pipeline

### 5. Production-Ready
- Comprehensive error handling
- Structured logging
- Scaler persistence for consistent preprocessing
- Health check endpoints

---

## Advanced Usage

### Custom Configuration from Dictionary

```python
from ml_core import MLConfig

custom_config = {
    'data': {
        'test_size': 0.25,
        'random_state': 100
    },
    'model': {
        'model_type': 'random_forest',
        'hyperparameters': {
            'n_estimators': 200,
            'max_depth': 10
        }
    }
}

config = MLConfig.from_dict(custom_config)
```

### Programmatic Model Comparison

```python
from ml_core import ModelTrainer, ModelConfig

configs = [
    ('Random Forest', {'model_type': 'random_forest', 'hyperparameters': {'n_estimators': 100}}),
    ('Logistic Regression', {'model_type': 'logistic_regression', 'hyperparameters': {'max_iter': 1000}})
]

results = []
for name, config_dict in configs:
    config = ModelConfig(**config_dict)
    trainer = ModelTrainer(config)
    trainer.train(X_train, y_train)
    metrics = trainer.evaluate(X_test, y_test)
    results.append((name, metrics))

# Compare results
from ml_core import ModelEvaluator
evaluator = ModelEvaluator()
evaluator.compare_models(results)
```

---

## Future Enhancements

1. **Model Versioning**: Track model versions and lineage
2. **Experiment Tracking**: Integration with MLflow or Weights & Biases
3. **Hyperparameter Tuning**: Grid search / Random search support
4. **Cross-Validation**: K-fold cross-validation
5. **Feature Selection**: Automated feature selection
6. **Data Validation**: Schema validation using Pydantic
7. **Pipeline Serialization**: Save entire pipeline (preprocessing + model)
8. **A/B Testing**: Support for model comparison in production

---

## Troubleshooting

### Issue: ModuleNotFoundError for ml_core

**Solution**: Ensure you're running scripts from the project root directory:
```bash
cd /home/work_satheesha/SE4ML_Assignment
python train_model.py
```

### Issue: FileNotFoundError for model/scaler

**Solution**: Run `train_model.py` first to generate required files:
```bash
python train_model.py
python evaluate_model.py  # Now this will work
```

### Issue: Prediction service fails to start

**Solution**: Ensure model and scaler files exist in `models/` directory:
```bash
ls -la models/
# Should show: diabetes_model.pkl, scaler.pkl, test_data.pkl
```

---

## Summary

This refactoring transforms a monolithic ML application into a well-structured, production-ready codebase following software engineering best practices:

✅ **Modular OOP Design**: Clear separation of concerns
✅ **SOLID Principles**: Maintainable and extensible
✅ **Configuration Management**: Centralized settings
✅ **Comprehensive Logging**: Track execution flow
✅ **Error Handling**: Graceful failure handling
✅ **Type Safety**: Type hints throughout
✅ **Reusable Components**: DRY principle
✅ **Production-Ready**: Scaler persistence, health checks
✅ **Well-Documented**: Clear docstrings and comments

The refactored code is ready for production deployment and future enhancements!
