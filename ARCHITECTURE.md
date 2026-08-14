# ML Application Architecture

## High-Level Architecture Diagram

```
┌─────────────────────────────────────────────────────────────────┐
│                    ML APPLICATION ARCHITECTURE                   │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                         USER INTERFACE                           │
├─────────────────────────────────────────────────────────────────┤
│  train_model.py  │  evaluate_model.py  │  ml_prediction_service.py │
└────────┬─────────┴──────────┬───────────┴──────────┬─────────────┘
         │                    │                      │
         │                    │                      │
         ▼                    ▼                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                         ML CORE PACKAGE                          │
├─────────────────┬────────────────────┬───────────────────────────┤
│  config.py      │  utils.py          │  __init__.py              │
│  (Configuration)│  (Logging/Utils)   │  (Package Exports)        │
└─────────────────┴────────────────────┴───────────────────────────┘

┌──────────────────┐  ┌──────────────────┐  ┌──────────────────────┐
│ Data Ingestion   │  │ Feature Eng.     │  │ Model Training       │
├──────────────────┤  ├──────────────────┤  ├──────────────────────┤
│ • DataLoader     │→ │ • FeatureScaler  │→ │ • ModelFactory       │
│ • DataValidator  │  │ • MissingHandler │  │ • ModelTrainer       │
│ • DataSplitter   │  │ • FeatureEngineer│  │ • ModelEvaluator     │
│ • DataIngestion  │  │                  │  │                      │
└──────────────────┘  └──────────────────┘  └──────────────────────┘
         │                     │                      │
         │                     │                      │
         └─────────────────────┴──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │     Inference        │
                    ├──────────────────────┤
                    │ • ModelPredictor     │
                    │ • PredictionService  │
                    └──────────────────────┘
                               │
                               ▼
                    ┌──────────────────────┐
                    │  Saved Artifacts     │
                    ├──────────────────────┤
                    │ • Model (.pkl)       │
                    │ • Scaler (.pkl)      │
                    │ • Test Data (.pkl)   │
                    └──────────────────────┘
```

---

## Component Responsibilities

### 1. Configuration Layer (`config.py`)
**Responsibility**: Centralized configuration management

**Classes**:
- `DataConfig`: Data loading and splitting settings
- `FeatureConfig`: Feature engineering settings
- `ModelConfig`: Model training settings
- `InferenceConfig`: Inference settings
- `MLConfig`: Master configuration

**Key Features**:
- Type-safe configuration using dataclasses
- Default values for all settings
- Easy customization and extension

---

### 2. Utilities Layer (`utils.py`)
**Responsibility**: Shared utilities and logging

**Classes/Functions**:
- `MLLogger`: Centralized logging
- `ProgressTracker`: Progress tracking
- `ensure_directory()`: Directory creation
- `save_json()` / `load_json()`: JSON I/O
- `validate_file_exists()`: File validation

**Key Features**:
- Consistent logging across all modules
- Reusable utility functions
- Error handling helpers

---

### 3. Data Ingestion Layer (`data_ingestion.py`)
**Responsibility**: Data loading, validation, and splitting

**Classes**:
```
DataIngestion (Facade)
    ├── DataLoader
    │   ├── load_from_url()
    │   ├── load_from_file()
    │   └── load_and_validate()
    ├── DataValidator
    │   ├── validate_dataframe()
    │   └── check_missing_values()
    └── DataSplitter
        └── split_data()
```

**Data Flow**:
```
Raw Data → Load → Validate → Split → (X_train, X_test, y_train, y_test)
```

---

### 4. Feature Engineering Layer (`feature_engineering.py`)
**Responsibility**: Preprocessing and feature transformation

**Classes**:
```
FeatureEngineer (Pipeline)
    ├── MissingValueHandler
    │   ├── fit()
    │   └── transform()
    └── FeatureScaler
        ├── fit()
        ├── transform()
        ├── save()
        └── load()
```

**Transformation Pipeline**:
```
Raw Features → Handle Missing → Scale Features → Processed Features
```

**Supported Strategies**:
- **Missing Values**: mean, median, zero
- **Scaling**: standard, minmax, robust

---

### 5. Model Training Layer (`model_training.py`)
**Responsibility**: Model creation, training, and evaluation

**Classes**:
```
ModelTrainer (Orchestrator)
    ├── ModelFactory
    │   └── create_model()
    ├── ModelEvaluator
    │   ├── evaluate()
    │   └── compare_models()
    └── Training Methods
        ├── train()
        ├── evaluate()
        ├── save_model()
        └── get_feature_importance()
```

**Training Pipeline**:
```
Processed Data → Create Model → Train → Evaluate → Save Artifacts
```

**Supported Models**:
- Random Forest (default)
- Logistic Regression
- SVM
- *Extensible for more*

---

### 6. Inference Layer (`inference.py`)
**Responsibility**: Model loading and predictions

**Classes**:
```
PredictionService (High-level API)
    └── ModelPredictor (Low-level)
        ├── load_model()
        ├── load_preprocessor()
        ├── predict()
        ├── predict_single()
        └── predict_batch()
```

**Prediction Pipeline**:
```
Raw Input → Validate → Preprocess (using saved scaler) → Predict → Return Results
```

**Input Formats Supported**:
- DataFrame
- Dictionary (single or batch)
- List of values
- List of dictionaries

---

## Design Patterns Used

### 1. Facade Pattern
- `DataIngestion`: Simplifies data pipeline
- `FeatureEngineer`: Simplifies preprocessing pipeline
- `PredictionService`: Simplifies prediction interface

### 2. Factory Pattern
- `ModelFactory`: Creates model instances based on type

### 3. Strategy Pattern
- `MissingValueHandler`: Different strategies for handling missing values
- `FeatureScaler`: Different scaling strategies

### 4. Template Method Pattern
- `BasePreprocessor`: Abstract base class defining preprocessing interface

### 5. Dependency Injection
- All components accept configuration objects
- Easy to swap implementations

---

## Data Flow Diagram

### Training Flow
```
┌─────────────┐
│  train_model│
└──────┬──────┘
       │
       ▼
┌──────────────────┐
│ Data Ingestion   │
│ (Load & Split)   │
└────────┬─────────┘
         │
         ▼
    ┌────────┐
    │ X_train│  y_train
    │ X_test │  y_test
    └────┬───┘
         │
         ▼
┌──────────────────┐
│ Feature Engineer │
│ (Preprocess)     │
└────────┬─────────┘
         │
         ▼
   ┌─────────────┐
   │X_train_proc │
   │X_test_proc  │
   └──────┬──────┘
          │
          ▼
┌──────────────────┐
│ Model Trainer    │
│ (Train & Eval)   │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│  Save Artifacts  │
│ • model.pkl      │
│ • scaler.pkl     │
│ • test_data.pkl  │
└──────────────────┘
```

### Inference Flow
```
┌─────────────────┐
│ ml_prediction_  │
│    service      │
└────────┬────────┘
         │
         ▼
┌──────────────────┐
│ Load Artifacts   │
│ • model.pkl      │
│ • scaler.pkl     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Receive Request  │
│ (JSON input)     │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Prediction Svc   │
│ (Preprocess +    │
│  Predict)        │
└────────┬─────────┘
         │
         ▼
┌──────────────────┐
│ Return Response  │
│ (predictions +   │
│  probabilities)  │
└──────────────────┘
```

---

## SOLID Principles Application

### Single Responsibility Principle (SRP) ✅
Each class has one reason to change:
- `DataLoader` → Changes in data source
- `FeatureScaler` → Changes in scaling logic
- `ModelTrainer` → Changes in training logic

### Open/Closed Principle (OCP) ✅
Open for extension, closed for modification:
- Add new models via `ModelFactory` without modifying existing code
- Add new scalers via `FeatureScaler` without breaking existing functionality

### Liskov Substitution Principle (LSP) ✅
Derived classes can replace base classes:
- All preprocessors implement `BasePreprocessor` interface
- Can swap preprocessing strategies seamlessly

### Interface Segregation Principle (ISP) ✅
Clients don't depend on unused methods:
- `BasePreprocessor` has minimal interface (fit, transform)
- Each component exposes only necessary methods

### Dependency Inversion Principle (DIP) ✅
Depend on abstractions, not concretions:
- Components depend on `Config` dataclasses (abstractions)
- `ModelFactory` returns abstract model interface

---

## Error Handling Strategy

### Validation Errors
- `ValueError`: Invalid configuration or data
- `FileNotFoundError`: Missing files
- Meaningful error messages with context

### Runtime Errors
- Try-catch blocks in critical sections
- Graceful degradation
- Logging before raising errors

### API Errors
- HTTP status codes (400, 500, 503)
- JSON error responses
- Request validation

---

## Logging Strategy

### Log Levels
- `INFO`: Normal operation flow
- `WARNING`: Potential issues (missing values)
- `ERROR`: Failures and exceptions

### Log Format
```
YYYY-MM-DD HH:MM:SS - module_name - LEVEL - message
```

### Logged Information
- Pipeline stages (started/completed)
- Data statistics (rows, columns, distributions)
- Model metrics (accuracy, F1, etc.)
- Errors and exceptions

---

## Testing Strategy

### Unit Tests (Recommended)
```python
# Test data validation
def test_data_validator():
    validator = DataValidator(config)
    df = pd.DataFrame(...)
    assert validator.validate_dataframe(df) == True

# Test feature scaling
def test_feature_scaler():
    scaler = FeatureScaler(scaler_type='standard')
    X_scaled = scaler.fit_transform(X)
    assert X_scaled.mean().abs().max() < 0.01
```

### Integration Tests (Recommended)
```python
def test_full_pipeline():
    # Data ingestion
    ingestion = DataIngestion()
    X_train, X_test, y_train, y_test = ingestion.run()

    # Feature engineering
    engineer = FeatureEngineer()
    X_train_proc = engineer.fit_transform(X_train)

    # Training
    trainer = ModelTrainer()
    trainer.train(X_train_proc, y_train)
    metrics = trainer.evaluate(X_test_proc, y_test)

    assert metrics['accuracy'] > 0.7
```

---

## Performance Considerations

### Memory Efficiency
- Streaming data loading for large datasets
- In-place transformations where possible
- Garbage collection of intermediate results

### Computation Efficiency
- Vectorized operations (NumPy/Pandas)
- Sklearn's efficient implementations
- Caching of fitted transformers

### Scalability
- Batch prediction support
- Stateless prediction service
- Horizontal scaling of API (multiple workers)

---

## Summary

This architecture demonstrates:

✅ **Modularity**: Clear separation of concerns
✅ **Maintainability**: Easy to understand and modify
✅ **Extensibility**: Simple to add new features
✅ **Testability**: Components can be tested independently
✅ **Reusability**: Components work across different projects
✅ **Production-Ready**: Error handling, logging, persistence
✅ **Best Practices**: SOLID principles, design patterns
✅ **Type Safety**: Type hints throughout
✅ **Documentation**: Comprehensive docstrings

The refactored codebase transforms a simple script-based ML application into an enterprise-grade, production-ready system!
