## PRODUCTION DEPLOYMENT & SECURITY GUIDE (Task 9)

## Overview

This document describes approaches for testing/experimentation in production and security considerations for the ML system.

---

## Production Testing Strategies

### 1. Shadow Deployment

**Approach**: Run new model alongside production model without affecting users.

#### Implementation

```python
class ShadowDeployment:
    """
    Shadow deployment for ML models.

    Runs both production and candidate models in parallel,
    comparing results without affecting users.
    """

    def __init__(self, production_model, candidate_model):
        self.production_model = production_model
        self.candidate_model = candidate_model
        self.logger = MLLogger.get_logger(__name__)

    def predict(self, X):
        """Make predictions with both models."""
        # Production prediction (returned to user)
        prod_prediction = self.production_model.predict(X)

        # Shadow prediction (logged for comparison)
        try:
            shadow_prediction = self.candidate_model.predict(X)

            # Log comparison metrics
            self._log_comparison(prod_prediction, shadow_prediction)

        except Exception as e:
            self.logger.error(f"Shadow model failed: {e}")

        # Always return production prediction
        return prod_prediction

    def _log_comparison(self, prod_pred, shadow_pred):
        """Log differences between models."""
        agreement_rate = np.mean(prod_pred == shadow_pred)

        self.logger.info(f"Shadow Model Agreement: {agreement_rate:.2%}")

        # Store metrics for analysis
        metrics = {
            'timestamp': datetime.now(),
            'agreement_rate': agreement_rate,
            'differences': np.sum(prod_pred != shadow_pred)
        }

        # Save to database or monitoring system
        self._save_metrics(metrics)
```

#### Benefits
- ✅ Zero risk to users
- ✅ Real production traffic testing
- ✅ Performance comparison under actual load
- ✅ Gradual confidence building

#### Monitoring

```python
# Track shadow model performance
shadow_metrics = {
    'agreement_rate': 0.95,  # Should be high initially
    'latency_overhead': '5ms',
    'error_rate': 0.001
}

# Gradual rollout criteria
if shadow_metrics['agreement_rate'] > 0.92:
    proceed_to_canary_deployment()
```

---

### 2. Canary Release

**Approach**: Gradually route traffic to new model, starting with small percentage.

#### Implementation

```python
class CanaryDeployment:
    """
    Canary deployment with gradual traffic shifting.

    Routes percentage of traffic to new model,
    monitoring metrics before increasing percentage.
    """

    def __init__(self, production_model, canary_model, canary_percentage=5):
        self.production_model = production_model
        self.canary_model = canary_model
        self.canary_percentage = canary_percentage
        self.logger = MLLogger.get_logger(__name__)

    def predict(self, X, user_id=None):
        """Route request to appropriate model."""
        # Determine routing (consistent per user)
        if self._should_use_canary(user_id):
            model = self.canary_model
            model_version = 'canary'
        else:
            model = self.production_model
            model_version = 'production'

        # Make prediction
        prediction = model.predict(X)

        # Log for monitoring
        self._log_prediction(model_version, prediction)

        return prediction

    def _should_use_canary(self, user_id):
        """Determine if request should use canary model."""
        if user_id is None:
            # Random routing
            return np.random.rand() < (self.canary_percentage / 100)
        else:
            # Consistent hashing for user
            hash_val = hash(user_id) % 100
            return hash_val < self.canary_percentage

    def increase_canary_percentage(self, new_percentage):
        """Gradually increase canary traffic."""
        self.logger.info(
            f"Increasing canary from {self.canary_percentage}% "
            f"to {new_percentage}%"
        )
        self.canary_percentage = new_percentage
```

#### Rollout Plan

```python
# Week 1: 5% traffic
canary.canary_percentage = 5
monitor_metrics(duration_days=2)

# If metrics good, week 2: 25% traffic
if metrics_acceptable():
    canary.canary_percentage = 25
    monitor_metrics(duration_days=2)

# Week 3: 50% traffic
if metrics_acceptable():
    canary.canary_percentage = 50
    monitor_metrics(duration_days=2)

# Week 4: 100% (full deployment)
if metrics_acceptable():
    promote_canary_to_production()
```

#### Monitoring Metrics

```python
# Key metrics to monitor during canary
canary_health_check = {
    'prediction_latency_p95': '< 200ms',
    'error_rate': '< 1%',
    'accuracy_degradation': '< 2%',
    'user_feedback_score': '> 4.0/5.0'
}

# Automated rollback if thresholds exceeded
if metrics_exceed_thresholds(canary_health_check):
    automatic_rollback()
```

---

### 3. A/B Testing

**Approach**: Compare two models with statistical rigor.

#### Implementation

```python
class ABTest:
    """
    A/B testing for model comparison.

    Randomly assigns users to control (A) or treatment (B) groups,
    tracking metrics for statistical comparison.
    """

    def __init__(self, model_a, model_b, test_name='diabetes_model_v2'):
        self.model_a = model_a  # Control
        self.model_b = model_b  # Treatment
        self.test_name = test_name
        self.user_assignments = {}  # user_id -> 'A' or 'B'
        self.logger = MLLogger.get_logger(__name__)

    def predict(self, X, user_id):
        """Make prediction and track for A/B test."""
        # Assign user to group (consistent assignment)
        group = self._assign_group(user_id)

        # Select model
        model = self.model_a if group == 'A' else self.model_b

        # Make prediction
        prediction = model.predict(X)

        # Track for analysis
        self._track_event(user_id, group, prediction)

        return prediction

    def _assign_group(self, user_id):
        """Assign user to A or B group."""
        if user_id not in self.user_assignments:
            # 50/50 split
            self.user_assignments[user_id] = 'A' if hash(user_id) % 2 == 0 else 'B'

        return self.user_assignments[user_id]

    def _track_event(self, user_id, group, prediction):
        """Track prediction for analysis."""
        event = {
            'timestamp': datetime.now(),
            'test_name': self.test_name,
            'user_id': user_id,
            'group': group,
            'prediction': prediction
        }

        # Store in database or analytics system
        analytics.track_event(event)

    def analyze_results(self):
        """Analyze A/B test results."""
        # Fetch data from analytics
        data_a = analytics.get_group_metrics('A')
        data_b = analytics.get_group_metrics('B')

        # Statistical test (e.g., t-test, chi-square)
        from scipy.stats import ttest_ind

        statistic, p_value = ttest_ind(data_a['conversion_rate'], data_b['conversion_rate'])

        results = {
            'group_a_conversion': np.mean(data_a['conversion_rate']),
            'group_b_conversion': np.mean(data_b['conversion_rate']),
            'p_value': p_value,
            'statistically_significant': p_value < 0.05,
            'winner': 'B' if np.mean(data_b['conversion_rate']) > np.mean(data_a['conversion_rate']) else 'A'
        }

        return results
```

#### Metrics to Track

```python
ab_test_metrics = {
    # Business metrics
    'user_engagement': 'time_on_platform',
    'conversion_rate': 'action_taken_rate',
    'user_satisfaction': 'feedback_score',

    # ML metrics
    'prediction_accuracy': 'verified_outcomes',
    'false_positive_rate': 'incorrect_positive_predictions',
    'false_negative_rate': 'missed_positive_cases',

    # Technical metrics
    'latency': 'p95_response_time',
    'error_rate': 'failed_requests'
}
```

---

## Security Considerations

### 1. Input Validation & Adversarial Defense

**Risk**: Malicious inputs designed to cause incorrect predictions or system compromise.

#### Implementation

```python
class SecureInputValidator:
    """
    Secure input validation for ML inference.

    Protects against:
    - Invalid/malicious inputs
    - Adversarial attacks
    - Data type exploits
    """

    def __init__(self):
        self.logger = MLLogger.get_logger(__name__)

    def validate_input(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Validate and sanitize input data.

        Args:
            input_data: Raw input data

        Returns:
            Validated and sanitized data

        Raises:
            ValueError: If input is invalid
        """
        # 1. Schema validation
        self._validate_schema(input_data)

        # 2. Type validation
        self._validate_types(input_data)

        # 3. Range validation
        self._validate_ranges(input_data)

        # 4. Adversarial input detection
        self._detect_adversarial(input_data)

        # 5. Sanitize
        sanitized_data = self._sanitize(input_data)

        return sanitized_data

    def _validate_schema(self, data: Dict[str, Any]):
        """Validate required fields are present."""
        required_fields = [
            'Pregnancies', 'Glucose', 'BloodPressure',
            'SkinThickness', 'Insulin', 'BMI',
            'DiabetesPedigreeFunction', 'Age'
        ]

        for field in required_fields:
            if field not in data:
                self.logger.warning(f"Missing required field: {field}")
                raise ValueError(f"Missing required field: {field}")

    def _validate_types(self, data: Dict[str, Any]):
        """Validate data types."""
        for field, value in data.items():
            if not isinstance(value, (int, float)):
                self.logger.warning(f"Invalid type for {field}: {type(value)}")
                raise ValueError(f"Invalid type for {field}: expected numeric")

    def _validate_ranges(self, data: Dict[str, Any]):
        """Validate value ranges to prevent adversarial inputs."""
        valid_ranges = {
            'Pregnancies': (0, 20),
            'Glucose': (0, 300),
            'BloodPressure': (0, 200),
            'SkinThickness': (0, 100),
            'Insulin': (0, 1000),
            'BMI': (10, 70),  # Realistic BMI range
            'DiabetesPedigreeFunction': (0, 3),
            'Age': (0, 120)
        }

        for field, (min_val, max_val) in valid_ranges.items():
            if field in data:
                value = data[field]
                if value < min_val or value > max_val:
                    self.logger.warning(
                        f"Value out of range for {field}: {value} "
                        f"(expected {min_val}-{max_val})"
                    )
                    raise ValueError(f"Value out of range for {field}")

    def _detect_adversarial(self, data: Dict[str, Any]):
        """Detect potential adversarial inputs."""
        # Check for extreme combinations that might be adversarial
        glucose = data.get('Glucose', 0)
        insulin = data.get('Insulin', 0)
        bmi = data.get('BMI', 0)

        # Example: Extremely high glucose with zero insulin is suspicious
        if glucose > 200 and insulin < 10:
            self.logger.warning("Suspicious input pattern detected")
            # Could reject or flag for review

        # Check for NaN or infinity values
        for field, value in data.items():
            if np.isnan(value) or np.isinf(value):
                raise ValueError(f"Invalid value for {field}: {value}")

    def _sanitize(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """Sanitize input data."""
        sanitized = {}

        for field, value in data.items():
            # Convert to float, clip to valid range
            value = float(value)

            # Clip extreme values
            if field in ['Glucose', 'BloodPressure', 'Insulin']:
                value = np.clip(value, 0, 1000)

            sanitized[field] = value

        return sanitized
```

#### Rate Limiting

```python
from fastapi import HTTPException, status
from collections import defaultdict
from datetime import datetime, timedelta

class RateLimiter:
    """Rate limiting for API endpoints."""

    def __init__(self, max_requests=100, time_window=60):
        self.max_requests = max_requests
        self.time_window = time_window  # seconds
        self.requests = defaultdict(list)

    def check_rate_limit(self, user_id: str):
        """Check if user has exceeded rate limit."""
        now = datetime.now()
        cutoff = now - timedelta(seconds=self.time_window)

        # Remove old requests
        self.requests[user_id] = [
            req_time for req_time in self.requests[user_id]
            if req_time > cutoff
        ]

        # Check limit
        if len(self.requests[user_id]) >= self.max_requests:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail=f"Rate limit exceeded. Max {self.max_requests} requests per {self.time_window}s"
            )

        # Add current request
        self.requests[user_id].append(now)
```

---

### 2. Model & Data Access Control

**Risk**: Unauthorized access to models or data.

#### Implementation

```python
class ModelAccessControl:
    """
    Access control for ML models and data.

    Implements:
    - Authentication
    - Authorization
    - Audit logging
    """

    def __init__(self):
        self.logger = MLLogger.get_logger(__name__)

    def check_permissions(self, user_id: str, resource: str, action: str) -> bool:
        """
        Check if user has permission for action on resource.

        Args:
            user_id: User identifier
            resource: Resource being accessed (e.g., 'model', 'data')
            action: Action being performed (e.g., 'read', 'write')

        Returns:
            True if permitted, False otherwise
        """
        # Check user permissions from database
        permissions = self._get_user_permissions(user_id)

        # Audit log
        self.logger.info(
            f"Access attempt: user={user_id}, resource={resource}, "
            f"action={action}"
        )

        # Check permission
        if (resource, action) in permissions:
            self.logger.info("Access granted")
            return True
        else:
            self.logger.warning("Access denied")
            return False

    def _get_user_permissions(self, user_id: str) -> set:
        """Fetch user permissions from database."""
        # Example: Fetch from database
        # In production, use proper RBAC system
        user_roles = database.get_user_roles(user_id)

        permissions = set()
        for role in user_roles:
            permissions.update(ROLE_PERMISSIONS[role])

        return permissions


# Role-based permissions
ROLE_PERMISSIONS = {
    'data_scientist': {
        ('model', 'read'),
        ('model', 'write'),
        ('data', 'read')
    },
    'api_user': {
        ('model', 'read'),  # Can use model for predictions
    },
    'admin': {
        ('model', 'read'),
        ('model', 'write'),
        ('data', 'read'),
        ('data', 'write'),
        ('system', 'admin')
    }
}
```

#### API Key Authentication

```python
from fastapi import Security, HTTPException
from fastapi.security import APIKeyHeader

api_key_header = APIKeyHeader(name="X-API-Key")

def verify_api_key(api_key: str = Security(api_key_header)):
    """Verify API key for authentication."""
    # Check API key in database
    if not is_valid_api_key(api_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key"
        )

    # Get user associated with API key
    user = get_user_from_api_key(api_key)

    # Check if key is active
    if not user.is_active:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="API key has been revoked"
        )

    return user


# Use in endpoint
@app.post("/predict")
async def predict(
    request: PredictionRequest,
    user: User = Depends(verify_api_key)
):
    """Prediction endpoint with authentication."""
    # Proceed with prediction
    pass
```

---

### 3. Data Privacy & Encryption

**Risk**: Sensitive data exposure.

#### Implementation

```python
from cryptography.fernet import Fernet
import hashlib

class DataPrivacyManager:
    """
    Manage data privacy and encryption.

    Implements:
    - Data encryption at rest
    - PII handling
    - Data anonymization
    """

    def __init__(self, encryption_key: bytes):
        self.cipher = Fernet(encryption_key)
        self.logger = MLLogger.get_logger(__name__)

    def encrypt_data(self, data: Dict[str, Any]) -> bytes:
        """Encrypt sensitive data."""
        import json

        json_data = json.dumps(data).encode()
        encrypted = self.cipher.encrypt(json_data)

        self.logger.info("Data encrypted")
        return encrypted

    def decrypt_data(self, encrypted_data: bytes) -> Dict[str, Any]:
        """Decrypt data."""
        import json

        decrypted = self.cipher.decrypt(encrypted_data)
        data = json.loads(decrypted.decode())

        self.logger.info("Data decrypted")
        return data

    def anonymize_pii(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        Anonymize personally identifiable information.

        For diabetes prediction, no direct PII in features,
        but this shows the approach.
        """
        anonymized = data.copy()

        # Hash user ID if present
        if 'user_id' in anonymized:
            user_id = anonymized['user_id']
            anonymized['user_id'] = hashlib.sha256(str(user_id).encode()).hexdigest()

        # Remove timestamps
        if 'timestamp' in anonymized:
            del anonymized['timestamp']

        return anonymized
```

---

## Complete Production Deployment Checklist

### Pre-Deployment

- [ ] Model tested in shadow mode (2+ weeks)
- [ ] Canary deployment successful (1 week at 5%, 25%, 50%)
- [ ] A/B test shows improvement (p < 0.05)
- [ ] Security audit completed
- [ ] Input validation implemented
- [ ] Rate limiting configured
- [ ] Access control enabled
- [ ] Encryption at rest enabled
- [ ] Monitoring dashboards created
- [ ] Alerting rules configured
- [ ] Rollback plan documented

### Deployment

- [ ] Blue-green deployment for zero downtime
- [ ] Health checks passing
- [ ] API documentation updated
- [ ] Client SDKs updated

### Post-Deployment

- [ ] Monitor key metrics (24/7 for first week)
- [ ] Review security logs daily
- [ ] Track model performance degradation
- [ ] Monitor data drift
- [ ] Review user feedback
- [ ] Incident response plan ready

---

## Summary

### Production Testing: Best Practices
1. **Shadow Deployment**: Zero-risk validation
2. **Canary Release**: Gradual rollout with monitoring
3. **A/B Testing**: Statistical validation of improvements

### Security: Best Practices
1. **Input Validation**: Prevent adversarial attacks
2. **Access Control**: RBAC and authentication
3. **Data Privacy**: Encryption and anonymization
4. **Rate Limiting**: Prevent abuse
5. **Audit Logging**: Track all access

Our implementation demonstrates production-ready ML deployment with comprehensive security!
