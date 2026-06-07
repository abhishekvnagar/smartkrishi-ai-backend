"""
🌦️ Weather Prediction Route
POST /predict/weather
Accepts lat/lon + optional farmerId → returns ML-based weather forecast,
risk analysis, and agricultural recommendations.

This is called by the Node.js backend's weather.controller.js (_fetchMLPrediction)
"""

from flask import Blueprint, request
from services.weather_prediction_service import predict_weather

weather_bp = Blueprint("weather", __name__)


@weather_bp.route("/predict/weather", methods=["POST"])
def predict():
    """
    Predict weather for a given location.

    Expected JSON body:
      - lat              (float) — required, latitude
      - lon              (float) — required, longitude
      - farmerId         (str)   — optional, for personalized predictions
      - sensorData       (dict)  — optional, current sensor readings
      - historical_api   (list)  — optional, 30 days of API weather history
      - historical_sensors (list) — optional, 30 days of sensor history
      - seasonal         (dict)  — optional, season/location features

    Returns JSON matching the Node.js WeatherData.mlPrediction schema:
      - forecast[]       → predicted daily weather (7 days)
      - hourly[]         → predicted hourly weather (24h)
      - droughtRisk      → "none" | "low" | "medium" | "high"
      - floodRisk        → "none" | "low" | "medium" | "high"
      - nextWeekRainTotal → mm of rain predicted
      - bestIrrigationDays → recommended irrigation dates
      - cropRecommendation → text advice
      - modelVersion     → version string
    """

    data = request.get_json(silent=True)

    if not data:
        return {"success": False, "message": "Request body must be JSON."}, 400

    lat = data.get("lat")
    lon = data.get("lon")
    farmer_id = data.get("farmerId")
    sensor_data = data.get("sensorData")

    # Historical data for LSTM (layers 1 and 2 data)
    historical_data = {
        "historical_api": data.get("historical_api", []),
        "historical_sensors": data.get("historical_sensors", []),
        "seasonal": data.get("seasonal", {})
    }

    if lat is None or lon is None:
        return {"success": False, "message": "lat and lon are required."}, 400

    try:
        lat = float(lat)
        lon = float(lon)
    except (ValueError, TypeError):
        return {"success": False, "message": "lat and lon must be valid numbers."}, 400

    if not (-90 <= lat <= 90) or not (-180 <= lon <= 180):
        return {"success": False, "message": "lat must be -90..90, lon must be -180..180."}, 400

    try:
        result = predict_weather(lat, lon, farmer_id, sensor_data, historical_data)
        return result, 200

    except Exception as e:
        return {"success": False, "message": f"Weather prediction failed: {str(e)}"}, 500
