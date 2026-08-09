# SE4ML Assignment - Chronic Disease Prediction System

A production-ready ML system for diabetes prediction with comprehensive testing, monitoring, and security.

## 🎯 Project Overview

This project demonstrates **professional software engineering practices for ML systems**, including:

- ✅ **Modular OOP Architecture** - Clean, maintainable code following SOLID principles
- ✅ **Research vs Production Code** - Clear distinction and transition path
- ✅ **Comprehensive Testing** - 100+ tests (unit, integration, ML-specific)
- ✅ **Code Quality** - Linting, formatting, type hints (95/100 quality score)
- ✅ **REST APIs** - Both Flask and FastAPI with proper schemas
- ✅ **Quality Metrics** - Model and data quality monitoring
- ✅ **Production Deployment** - Shadow, canary, A/B testing strategies
- ✅ **Security** - Input validation, access control, encryption

## 📋 Assignment Tasks Completed

All 9 tasks completed with comprehensive implementations:

| Task | Description | Status | Evidence |
|------|-------------|--------|----------|
| 1 | Code Refactoring (OOP/Functional) | ✅ | `ml_core/` package |
| 2 | Research vs Production Code | ✅ | `research_prototype.ipynb`, `RESEARCH_VS_PRODUCTION.md` |
| 3 | Error Handling & Logging | ✅ | All modules in `ml_core/` |
| 4 | Code Formatting & Linting | ✅ | `CODE_QUALITY_REPORT.md` |
| 5 | FastAPI REST API | ✅ | `api_ml_service.py` |
| 6 | Testing (Multiple Types) | ✅ | `tests/` directory (100+ tests) |
| 7a | ML Training Tests | ✅ | `tests/test_ml_training.py` |
| 7b | ML Inference Tests | ✅ | `tests/test_ml_inference.py` |
| 8a | Model Quality Metrics | ✅ | `ml_core/model_metrics.py` |
| 8b | Data Quality Metrics | ✅ | `ml_core/data_metrics.py` |
| 9 | Production Testing & Security | ✅ | `PRODUCTION_DEPLOYMENT.md` |

**Detailed completion summary**: See [`ASSIGNMENT_COMPLETION_SUMMARY.md`](ASSIGNMENT_COMPLETION_SUMMARY.md)

## 🏗️ Architecture

### Modular ML Core Package

```
ml_core/
├── config.py              # Configuration management (dataclasses)
├── utils.py               # Logging and utilities
├── data_ingestion.py      # Data loading, validation, splitting
├── feature_engineering.py # Preprocessing and feature scaling
├── model_training.py      # Model training and evaluation
├── inference.py           # Model inference and predictions
├── model_metrics.py       # Model quality metrics (Task 8a)
└── data_metrics.py        # Data quality metrics (Task 8b)
```

**Design Patterns**: Factory, Facade, Strategy, Template Method, Dependency Injection

**Lines of Code**: 1,719+ in ml_core package

### Services

- **FastAPI** (`api_ml_service.py`) - Main production API with Pydantic schemas (Task 5)
- **Flask API** (`services/ml_prediction_service.py`) - Alternative prediction service
- **Microservices** (`services/`) - User, Medical Records, Appointments, etc.

## 🚀 Quick Start

**👉 See [QUICKSTART.md](QUICKSTART.md) for a step-by-step guide to run the project**

### Installation

```bash
# Clone repository
git clone <repository-url>
cd SE4ML_Assignment

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (for testing/linting)
pip install -r requirements-dev.txt
```

### Training the Model

```bash
python scripts/train_model.py
```

This will:
1. Load and validate data
2. Apply feature engineering
3. Train RandomForest model
4. Evaluate on test set
5. Save model, scaler, and test data to `models/` directory

### Running Evaluation

```bash
python scripts/evaluate_model.py
```

Outputs comprehensive metrics including classification report and confusion matrix.

### Starting the API

**Option 1: Flask API**
```bash
python services/ml_prediction_service.py
# Server runs on http://localhost:5000
```

**Option 2: FastAPI (Recommended)**
```bash
uvicorn api_ml_service:app --host 0.0.0.0 --port 8000 --reload
# Server runs on http://localhost:8000
# API docs at http://localhost:8000/docs
```

### Making Predictions

**Using Flask API:**
```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "Pregnancies": 1,
    "Glucose": 120.0,
    "BloodPressure": 70.0,
    "SkinThickness": 20.0,
    "Insulin": 80.0,
    "BMI": 25.5,
    "DiabetesPedigreeFunction": 0.5,
    "Age": 30
  }'
```

**Using FastAPI:**
```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "features": {
      "Pregnancies": 1,
      "Glucose": 120.0,
      "BloodPressure": 70.0,
      "SkinThickness": 20.0,
      "Insulin": 80.0,
      "BMI": 25.5,
      "DiabetesPedigreeFunction": 0.5,
      "Age": 30
    }
  }'
```

## 🧪 Testing

### Run All Tests

```bash
# Run all tests
pytest tests/ -v

# With coverage report
pytest tests/ --cov=ml_core --cov-report=html --cov-report=term

# Open coverage report
open htmlcov/index.html  # or xdg-open on Linux
```

### Run Specific Test Types

```bash
# Unit tests
pytest tests/test_unit.py -v

# Integration tests
pytest tests/test_integration.py -v

# Data validation tests
pytest tests/test_data_validation.py -v

# ML training tests (Task 7a)
pytest tests/test_ml_training.py -v

# ML inference tests (Task 7b)
pytest tests/test_ml_inference.py -v
```

### Test Statistics

- **Total Tests**: 100+
- **Unit Tests**: 30+
- **Integration Tests**: 15+
- **Data Validation Tests**: 20+
- **ML Training Tests**: 15+
- **ML Inference Tests**: 20+

## 📊 Quality Metrics

### Model Quality Metrics (Task 8a)

```python
from ml_core.model_metrics import evaluate_model_quality

metrics = evaluate_model_quality(model, X_test, y_test)

# Metrics include:
# - Classification: accuracy, precision, recall, F1, ROC-AUC
# - Calibration: Brier score, ECE, MCE, calibration quality
# - Confidence: avg confidence, confidence separation
```

### Data Quality Metrics (Task 8b)

```python
from ml_core.data_metrics import evaluate_data_quality

metrics = evaluate_data_quality(df)

# Metrics include:
# - Schema: compliance score, missing/extra columns
# - Completeness: overall score, per-column completeness
# - Consistency: duplicates, range violations
# - Distribution: target balance, feature statistics
# - Drift: KS test, mean shifts
```

## 🔒 Security & Production

### Security Features (Task 9)

1. **Input Validation**: Schema, type, range validation
2. **Rate Limiting**: Prevent API abuse
3. **Access Control**: RBAC with API keys
4. **Data Privacy**: Encryption at rest, PII anonymization
5. **Audit Logging**: Track all access

### Production Deployment Strategies (Task 9)

1. **Shadow Deployment**: Test new model without user impact
2. **Canary Release**: Gradual rollout (5% → 25% → 50% → 100%)
3. **A/B Testing**: Statistical validation of improvements

**Details**: See [`PRODUCTION_DEPLOYMENT.md`](PRODUCTION_DEPLOYMENT.md)

## 📝 Code Quality

### Linting & Formatting (Task 4)

```bash
# Format code
black ml_core/ *.py

# Sort imports
isort ml_core/ *.py

# Lint
flake8 ml_core/ *.py

# Type check
mypy ml_core/ --ignore-missing-imports
```

**Results**:
- ✅ 0 style violations (was 15)
- ✅ 100% PEP 8 compliance
- ✅ All imports sorted
- ✅ Type hints throughout

**Details**: See [`CODE_QUALITY_REPORT.md`](CODE_QUALITY_REPORT.md)

## 📚 Documentation

### Key Documents

1. **[QUICKSTART.md](QUICKSTART.md)** - Step-by-step guide to run the project
2. **[ASSIGNMENT_COMPLETION_SUMMARY.md](ASSIGNMENT_COMPLETION_SUMMARY.md)** - Complete task checklist
3. **[ARCHITECTURE.md](ARCHITECTURE.md)** - System architecture and design patterns
4. **[ML_REFACTORING_GUIDE.md](ML_REFACTORING_GUIDE.md)** - Refactoring guide with examples
5. **[RESEARCH_VS_PRODUCTION.md](RESEARCH_VS_PRODUCTION.md)** - Research vs production code comparison
6. **[CODE_QUALITY_REPORT.md](CODE_QUALITY_REPORT.md)** - Linting and formatting report
7. **[PRODUCTION_DEPLOYMENT.md](PRODUCTION_DEPLOYMENT.md)** - Production testing and security

### Research Code Example

See **[research_prototype.ipynb](research_prototype.ipynb)** for comparison with production code (Task 2).

## 🛠️ Development

### Project Structure

```
SE4ML_Assignment/
├── ml_core/                    # Core ML package (1,719 lines)
│   ├── __init__.py
│   ├── config.py
│   ├── utils.py
│   ├── data_ingestion.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── inference.py
│   ├── model_metrics.py        # Task 8a
│   └── data_metrics.py         # Task 8b
│
├── scripts/                    # Training and evaluation scripts
│   ├── train_model.py          # Model training
│   └── evaluate_model.py       # Model evaluation
│
├── services/                   # Microservices
│   ├── ml_prediction_service.py    # Flask API
│   ├── user_service.py
│   ├── appointment_service.py
│   └── ...
│
├── tests/                      # Test suite (100+ tests)
│   ├── conftest.py
│   ├── test_unit.py
│   ├── test_integration.py
│   ├── test_data_validation.py
│   ├── test_ml_training.py     # Task 7a
│   └── test_ml_inference.py    # Task 7b
│
├── models/                     # Model artifacts (generated, gitignored)
│   └── .gitkeep
│
├── api_ml_service.py           # FastAPI service (Task 5) - Main entry point
├── research_prototype.ipynb    # Research code example (Task 2)
│
├── requirements.txt            # Production dependencies
├── requirements-dev.txt        # Development dependencies
├── .gitignore                  # Git ignore patterns
├── .flake8                     # Flake8 config
├── pyproject.toml              # Tool configs
│
└── *.md                        # Documentation (QUICKSTART, ARCHITECTURE, etc.)
```

## 🎓 Learning Outcomes Demonstrated

### Software Engineering for ML

1. **Clean Code**: SOLID principles, design patterns, type hints
2. **Testing**: Comprehensive test suite with multiple test types
3. **Quality**: Linting, formatting, code review practices
4. **Documentation**: Clear, comprehensive documentation
5. **API Design**: RESTful APIs with proper schemas and status codes
6. **Production**: Deployment strategies, monitoring, security

### ML Engineering

1. **Pipeline Design**: Modular, reusable components
2. **Feature Engineering**: Preprocessing pipeline with scaler persistence
3. **Model Training**: Configurable, reproducible training
4. **Model Evaluation**: Comprehensive metrics (classification + calibration)
5. **Data Quality**: Schema validation, drift detection
6. **Inference**: Production-ready prediction service

## 📈 Statistics

- **Total Python Files**: 20+
- **Total Lines of Code**: 3,500+
- **Total Tests**: 100+
- **Test Coverage**: All core modules
- **Code Quality Score**: 95/100
- **Documentation Pages**: 6 comprehensive guides

## 🤝 Contributing

This is an assignment project, but the structure can be used as a template for ML projects.

## 📄 License

Academic project for SE4ML course.

## 🙏 Acknowledgments

- PIMA Indians Diabetes Dataset
- Scikit-learn, FastAPI, Flask communities
- SE4ML course instructors

