"""
🩺 Health Check Route
"""

import os
from flask import Blueprint

health_bp = Blueprint("health", __name__)


@health_bp.route("/health", methods=["GET"])
def health_check():
    """Health check — reports server status and whether model files exist."""
    plant_model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        os.getenv("PLANT_DISEASE_MODEL_PATH", "models/plant_disease_model.tflite"),
    )
    weather_model_path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        os.getenv("WEATHER_PREDICTION_MODEL_PATH", "models/weather_prediction_model.keras"),
    )

    plant_ready = os.path.exists(plant_model_path)
    weather_ready = os.path.exists(weather_model_path)

    return {
        "success": True,
        "status": "ok",
        "service": "SmartKrishiAI ML Server",
        "models": {
            "plant_disease_detection": {
                "status": "ready" if plant_ready else "model_file_missing",
                "path": plant_model_path,
                "format": ".tflite",
            },
            "weather_prediction": {
                "status": "ready" if weather_ready else "model_file_missing",
                "path": weather_model_path,
                "format": ".keras",
            },
        },
    }, 200
