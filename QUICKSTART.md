# Quick Start Guide

This guide will help you get the Diabetes Prediction ML system up and running in minutes.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)

## Step 1: Install Dependencies

```bash
# Install production dependencies
pip install -r requirements.txt

# Optional: Install development dependencies (for testing and linting)
pip install -r requirements-dev.txt
```

**Dependencies installed:**
- scikit-learn (ML model)
- pandas, numpy (data processing)
- flask, fastapi, uvicorn (APIs)
- pytest (testing)

## Step 2: Train the Model

```bash
python scripts/train_model.py
```

**What happens:**
1. Downloads diabetes dataset from UCI repository
2. Validates and preprocesses data
3. Trains a RandomForest classifier
4. Evaluates model performance
5. Saves trained artifacts to `models/` directory:
   - `diabetes_model.pkl` - Trained model
   - `scaler.pkl` - Feature scaler
   - `test_data.pkl` - Test dataset

**Expected output:**
```
INFO - Loading data from URL...
INFO - Successfully loaded 768 records
INFO - Training model...
INFO - Model training completed
INFO - Model Accuracy: 0.XX
INFO - Files saved to models/
```

## Step 3: Run the API Service

You have two options - **FastAPI (recommended)** or Flask.

### Option A: FastAPI (Recommended)

```bash
uvicorn api_ml_service:app --host 0.0.0.0 --port 8000 --reload
```

- API runs at: http://localhost:8000
- **Interactive docs**: http://localhost:8000/docs
- **Alternative docs**: http://localhost:8000/redoc

### Option B: Flask API

```bash
python services/ml_prediction_service.py
```

- API runs at: http://localhost:5000

## Step 4: Make Predictions

### Using FastAPI (Interactive Docs)

1. Open http://localhost:8000/docs in your browser
2. Click on `POST /predict`
3. Click "Try it out"
4. Use this example request:

```json
{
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
}
```

5. Click "Execute"

### Using cURL (Command Line)

**FastAPI:**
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

**Flask API:**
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

### Using Python

```python
import requests

# FastAPI
response = requests.post(
    "http://localhost:8000/predict",
    json={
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
    }
)

print(response.json())
```

**Expected Response:**
```json
{
  "prediction": 0,
  "prediction_label": "No Diabetes",
  "probability": 0.85,
  "probabilities": {
    "no_diabetes": 0.85,
    "diabetes": 0.15
  },
  "confidence": "high",
  "model_version": "1.0.0"
}
```

## Step 5: Evaluate the Model (Optional)

```bash
python scripts/evaluate_model.py
```

**Output includes:**
- Accuracy, Precision, Recall, F1-Score
- Confusion Matrix
- Classification Report
- Model quality metrics (calibration, confidence)

## Step 6: Run Tests (Optional)

```bash
# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=ml_core --cov-report=term

# Run specific test types
pytest tests/test_ml_training.py -v     # ML training tests
pytest tests/test_ml_inference.py -v    # ML inference tests
pytest tests/test_data_validation.py -v # Data validation tests
```

## Troubleshooting

### Error: "Model file not found"

**Problem:** API started before training the model

**Solution:** Run `python scripts/train_model.py` first

### Error: "Module not found"

**Problem:** Dependencies not installed

**Solution:** Run `pip install -r requirements.txt`

### Error: "Port already in use"

**Problem:** Another service is using the port

**Solution:**
- For FastAPI: Change port `uvicorn api_ml_service:app --port 8001`
- For Flask: Edit `services/ml_prediction_service.py` and change port in `app.run()`

### Error: "Connection refused" when making predictions

**Problem:** API service is not running

**Solution:** Start the API service first (Step 3)

## Project Structure

```
SE4ML_Assignment/
├── ml_core/              # Core ML modules
├── scripts/              # Training and evaluation scripts
│   ├── train_model.py
│   └── evaluate_model.py
├── services/             # Microservices
│   └── ml_prediction_service.py (Flask)
├── api_ml_service.py     # Main FastAPI service
├── models/               # Trained model artifacts (generated)
└── tests/                # Test suite
```

## Next Steps

- Read [ARCHITECTURE.md](ARCHITECTURE.md) for system design details
- Read [PRODUCTION_DEPLOYMENT.md](PRODUCTION_DEPLOYMENT.md) for deployment strategies
- Explore the interactive API docs at http://localhost:8000/docs
- Run the test suite to verify everything works
- Check [CODE_QUALITY_REPORT.md](CODE_QUALITY_REPORT.md) for code quality metrics

## Quick Command Reference

```bash
# Install
pip install -r requirements.txt

# Train
python scripts/train_model.py

# Evaluate
python scripts/evaluate_model.py

# Run API (FastAPI)
uvicorn api_ml_service:app --reload

# Run API (Flask)
python services/ml_prediction_service.py

# Test
pytest tests/ -v

# Format code
black ml_core/ scripts/ services/

# Lint
flake8 ml_core/ scripts/ services/
```

## Need Help?

- Check the [README.md](README.md) for comprehensive documentation
- Review test files in `tests/` for usage examples
- Check the API documentation at http://localhost:8000/docs
