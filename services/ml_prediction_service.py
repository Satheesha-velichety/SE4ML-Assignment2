"""
ml_prediction_service.py

Refactored Flask prediction service using the modular ml_core package.
This service provides REST API endpoints for model predictions with proper
preprocessing using the same pipeline as training.
"""

from flask import Flask, request, jsonify
import logging

from ml_core import PredictionService, MLConfig

# Initialize Flask app
app = Flask(__name__)

# Configure logging
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# Initialize prediction service globally
prediction_service = None


def initialize_service():
    """Initialize the prediction service with model and scaler."""
    global prediction_service

    try:
        config = MLConfig()
        model_path = config.inference.model_path
        scaler_path = config.inference.scaler_path

        logger.info(f"Loading model from: {model_path}")
        logger.info(f"Loading scaler from: {scaler_path}")

        prediction_service = PredictionService(model_path=model_path, scaler_path=scaler_path)

        logger.info("Prediction service initialized successfully")

    except FileNotFoundError as e:
        logger.error(f"Model or scaler file not found: {e}")
        logger.error("Please run train_model.py first to generate the required files")
        raise

    except Exception as e:
        logger.error(f"Failed to initialize prediction service: {e}")
        raise


@app.route("/health", methods=["GET"])
def health():
    """
    Health check endpoint.

    Returns:
        JSON response with service status
    """
    if prediction_service is None:
        return (
            jsonify({"status": "not_ready", "message": "Prediction service not initialized"}),
            503,
        )

    health_status = prediction_service.health_check()
    status_code = 200 if health_status["status"] == "ready" else 503

    return jsonify(health_status), status_code


@app.route("/predict", methods=["POST"])
def predict():
    """
    Prediction endpoint.

    Accepts JSON with various formats:
    - Single record with features list: {"features": [val1, val2, ...]}
    - Single record with named features: {"Pregnancies":..., "Glucose":..., ...}
    - Multiple records: {"instances": [[...], [...]]} or list of dicts

    Returns:
        JSON response with predictions and optionally probabilities
    """
    if prediction_service is None:
        return jsonify({"error": "Prediction service not initialized"}), 503

    # Get request data
    data = request.get_json(force=True)

    if not data:
        return jsonify({"error": "Empty request body"}), 400

    try:
        # Make predictions using the prediction service
        # The service handles all preprocessing automatically
        result = prediction_service.predict(data=data, return_probabilities=True)

        logger.info(f"Prediction successful for {len(result['predictions'])} samples")
        return jsonify(result), 200

    except ValueError as e:
        logger.warning(f"Invalid input data: {e}")
        return jsonify({"error": f"Invalid input: {str(e)}"}), 400

    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return jsonify({"error": f"Prediction failed: {str(e)}"}), 500


@app.route("/model/info", methods=["GET"])
def model_info():
    """
    Get information about the loaded model.

    Returns:
        JSON response with model information
    """
    if prediction_service is None:
        return jsonify({"error": "Prediction service not initialized"}), 503

    config = MLConfig()

    info = {
        "model_type": config.model.model_type,
        "model_path": str(config.inference.model_path),
        "scaler_path": str(config.inference.scaler_path),
        "expected_features": config.features.features_to_scale,
        "scaler_type": config.features.scaler_type,
        "status": "ready",
    }

    return jsonify(info), 200


@app.errorhandler(404)
def not_found(error):
    """Handle 404 errors."""
    return (
        jsonify(
            {
                "error": "Endpoint not found",
                "available_endpoints": ["/health", "/predict", "/model/info"],
            }
        ),
        404,
    )


@app.errorhandler(500)
def internal_error(error):
    """Handle 500 errors."""
    logger.error(f"Internal server error: {error}")
    return jsonify({"error": "Internal server error"}), 500


if __name__ == "__main__":
    # Initialize the prediction service
    try:
        initialize_service()
    except Exception as e:
        logger.error(f"Failed to start service: {e}")
        exit(1)

    # Run Flask app (development mode only)
    # For production, use a WSGI server like gunicorn:
    # gunicorn -w 4 -b 0.0.0.0:5000 ml_prediction_service:app
    logger.info("Starting Flask application on http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=False)
