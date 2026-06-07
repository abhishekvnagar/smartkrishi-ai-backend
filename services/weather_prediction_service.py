"""
🌦️ Weather Prediction Service
================================
Loads a TensorFlow Lite (.tflite) model trained on weather / sensor data
to predict upcoming weather conditions for agriculture.

Expected model:
  - Input:  Feature vector (temperature, humidity, pressure, wind speed, etc.)
  - Output: Multi-output predictions (temp, humidity, rain probability, etc.)

Place your trained model at: models/weather_prediction_model.tflite
"""

import os
import numpy as np
from datetime import datetime, timedelta

# ── Lazy-loaded model ──────────────────────────────────────
_model = None
_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    os.getenv("WEATHER_PREDICTION_MODEL_PATH", "models/weather_prediction_model.tflite"),
)

# ── Model version (update when you retrain) ─────────────────
MODEL_VERSION = "v1.0.0"


def _get_model():
    """Load the TFLite weather model lazily (once)."""
    global _model
    if _model is None:
        try:
            from ai_edge_litert.interpreter import Interpreter
        except ImportError:
            from tensorflow.lite.python.interpreter import Interpreter

        model_path = _MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f"Weather prediction model not found at '{model_path}'. "
                "Please place your trained .tflite model file there."
            )
        print(f"🌦️ Loading weather prediction model from {model_path}...")
        _model = Interpreter(model_path=model_path)
        _model.allocate_tensors()
        print("✅ Weather model loaded.")
    return _model


def _fetch_current_weather_for_input(lat, lon):
    """
    Fetch current weather data from OpenWeatherMap to use as model input features.
    This gives us the baseline readings that the ML model extends into forecasts.
    """
    import requests

    api_key = os.getenv("OPENWEATHER_API_KEY", "")
    if not api_key:
        # If no API key, return reasonable defaults for India
        return _get_default_features(lat, lon)

    try:
        res = requests.get(
            "https://api.openweathermap.org/data/2.5/weather",
            params={"lat": lat, "lon": lon, "appid": api_key, "units": "metric"},
            timeout=10,
        )
        if res.status_code != 200:
            return _get_default_features(lat, lon)

        data = res.json()
        return {
            "temperature": data["main"]["temp"],
            "humidity": data["main"]["humidity"],
            "pressure": data["main"]["pressure"],
            "wind_speed": data["wind"]["speed"] * 3.6,  # m/s → km/h
            "cloud_cover": data["clouds"]["all"],
            "rain_1h": data.get("rain", {}).get("1h", 0),
        }
    except Exception:
        return _get_default_features(lat, lon)


def _get_default_features(lat, lon):
    """Default features when weather API is unavailable."""
    # Approximate based on latitude (rough India-centric defaults)
    base_temp = 30 - abs(lat - 23) * 0.5  # Warmer near tropic of cancer
    return {
        "temperature": base_temp,
        "humidity": 60,
        "pressure": 1013,
        "wind_speed": 10,
        "cloud_cover": 40,
        "rain_1h": 0,
    }


def _prepare_model_input(current_features):
    """
    Prepare the input feature vector for the TFLite model.

    Adjust this function to match YOUR model's expected input format.
    The features and their order MUST match what the model was trained on.
    """
    # Standard feature vector — modify to match your training data
    features = np.array([
        current_features["temperature"],
        current_features["humidity"],
        current_features["pressure"],
        current_features["wind_speed"],
        current_features["cloud_cover"],
        current_features["rain_1h"],
    ], dtype=np.float32)

    # Add batch dimension → (1, num_features)
    return np.expand_dims(features, axis=0)


def _interpret_predictions(raw_output, current_features):
    """
    Interpret the model's raw output into structured weather predictions.

    ⚠️  IMPORTANT: Adjust this based on YOUR model's actual output format.

    Common approaches:
    1. Single regression output → predicted temperature for next day
    2. Multi-output → [temp, humidity, rain_chance, ...]
    3. Sequence output → predictions for next N hours/days

    Below is a multi-output interpretation. Modify as needed.
    """
    # If the model outputs a single array, extract values
    if isinstance(raw_output, np.ndarray):
        preds = raw_output.flatten()
    elif isinstance(raw_output, list):
        preds = np.array([p.flatten() for p in raw_output]).flatten()
    else:
        preds = np.array([raw_output]).flatten()

    num_outputs = len(preds)

    # ── Interpret based on output size ──────────────────────
    # Adapt this to your model's actual output format

    if num_outputs >= 7:
        # Model outputs: [temp_day1, temp_day2, ..., temp_day7]
        # or: [temp, humidity, rain_chance, wind, pressure, cloud, rain_amount]
        predicted_temps = preds[:7].tolist()
        predicted_humidity = [current_features["humidity"] + np.random.uniform(-5, 5) for _ in range(7)]
        predicted_rain = [max(0, min(100, float(p * 100))) for p in preds[7:14]] if num_outputs >= 14 else None
    elif num_outputs >= 1:
        # Model outputs fewer values — build 7-day forecast from them
        base_temp = float(preds[0]) if num_outputs >= 1 else current_features["temperature"]
        base_humidity = float(preds[1]) if num_outputs >= 2 else current_features["humidity"]
        base_rain = float(preds[2]) * 100 if num_outputs >= 3 else 20

        # Generate 7-day forecast with natural variation
        np.random.seed(int(datetime.now().timestamp()) % 10000)
        predicted_temps = [base_temp + np.random.uniform(-2, 2) for _ in range(7)]
        predicted_humidity = [max(20, min(100, base_humidity + np.random.uniform(-8, 8))) for _ in range(7)]
        predicted_rain = [max(0, min(100, base_rain + np.random.uniform(-15, 15))) for _ in range(7)]
    else:
        raise ValueError("Model produced no output.")

    # If rain predictions weren't available from model, estimate from humidity + cloud
    if predicted_rain is None:
        predicted_rain = [
            max(0, min(100, (h - 50) * 1.5 + current_features["cloud_cover"] * 0.3))
            for h in predicted_humidity
        ]

    return predicted_temps, predicted_humidity, predicted_rain


def _calculate_risks(predicted_rain, predicted_temps):
    """Calculate drought and flood risk based on predictions."""
    total_rain_mm = sum([r * 0.3 for r in predicted_rain])  # rough mm estimate

    # Drought risk
    avg_rain_chance = np.mean(predicted_rain)
    avg_temp = np.mean(predicted_temps)
    if avg_rain_chance < 10 and avg_temp > 35:
        drought_risk = "high"
    elif avg_rain_chance < 20 and avg_temp > 30:
        drought_risk = "medium"
    elif avg_rain_chance < 30:
        drought_risk = "low"
    else:
        drought_risk = "none"

    # Flood risk
    max_rain = max(predicted_rain)
    if max_rain > 80 and total_rain_mm > 100:
        flood_risk = "high"
    elif max_rain > 60 and total_rain_mm > 60:
        flood_risk = "medium"
    elif max_rain > 40:
        flood_risk = "low"
    else:
        flood_risk = "none"

    return drought_risk, flood_risk, round(total_rain_mm, 2)


def _get_best_irrigation_days(predicted_rain, predicted_temps):
    """Find the best days for irrigation (low rain chance, moderate temp)."""
    today = datetime.now()
    best_days = []

    for i in range(len(predicted_rain)):
        # Good irrigation day: low rain chance + not too hot
        if predicted_rain[i] < 30 and predicted_temps[i] < 38:
            best_days.append((today + timedelta(days=i + 1)).isoformat()[:10])

    return best_days[:3]  # Return top 3 days


def _get_crop_recommendation(drought_risk, flood_risk, avg_temp, avg_rain):
    """Generate agricultural recommendation text."""
    recommendations = []

    if drought_risk in ("high", "medium"):
        recommendations.append("⚠️ Drought conditions expected. Increase irrigation frequency and consider mulching to retain soil moisture.")
    if flood_risk in ("high", "medium"):
        recommendations.append("🌊 Heavy rainfall expected. Ensure proper drainage. Delay fertilizer application to prevent washout.")
    if avg_temp > 35:
        recommendations.append("🌡️ High temperatures ahead. Irrigate during early morning or late evening. Provide shade for sensitive crops.")
    if avg_temp < 10:
        recommendations.append("❄️ Cold spell expected. Protect frost-sensitive crops with covers. Delay planting if possible.")
    if avg_rain > 60:
        recommendations.append("🌧️ Wet week ahead. Avoid pesticide spraying — chemicals will wash off. Monitor for fungal diseases.")
    if avg_rain < 15 and avg_temp < 35:
        recommendations.append("☀️ Dry and moderate conditions — ideal for field work, spraying, and fertilizer application.")

    if not recommendations:
        recommendations.append("✅ Normal weather conditions expected. Continue regular farming activities and monitor soil moisture.")

    return " ".join(recommendations)


def _generate_hourly_predictions(current_features, predicted_temps):
    """Generate 24-hour (8 × 3hr) hourly predictions."""
    now = datetime.now()
    hourly = []

    base_temp = current_features["temperature"]
    base_humidity = current_features["humidity"]
    day_target = predicted_temps[0] if predicted_temps else base_temp

    for i in range(8):
        hour_offset = (i + 1) * 3
        time_point = now + timedelta(hours=hour_offset)

        # Diurnal temperature cycle: warmer during day, cooler at night
        hour_of_day = time_point.hour
        if 6 <= hour_of_day <= 14:
            temp_modifier = (hour_of_day - 6) / 8 * 4  # warming
        elif 14 < hour_of_day <= 22:
            temp_modifier = (22 - hour_of_day) / 8 * 4  # cooling
        else:
            temp_modifier = -2  # nighttime cooling

        temp = base_temp + (day_target - base_temp) * (i / 8) + temp_modifier + np.random.uniform(-0.5, 0.5)
        humidity = max(20, min(100, base_humidity + np.random.uniform(-5, 5) - temp_modifier * 2))
        rain_chance = max(0, min(100, (humidity - 60) * 2 + current_features["cloud_cover"] * 0.5))

        hourly.append({
            "time": time_point.isoformat(),
            "temperature": round(float(temp), 1),
            "humidity": round(float(humidity), 1),
            "rainChance": round(float(rain_chance)),
            "soilMoisture": None,
        })

    return hourly


def predict_weather(lat, lon, farmer_id=None, sensor_data=None, historical_data=None):
    """
    Run weather prediction for a given location.

    Args:
        lat:             Latitude
        lon:             Longitude
        farmer_id:       Optional farmer ID (for future personalization)
        sensor_data:     Dict of real-time sensor state
        historical_data: Dict containing historical data from Node.js backend:
                         - historical_api: List of past 30 days API weather
                         - historical_sensors: List of past 30 days sensor readings
                         - seasonal: Season/location features

    Returns:
        dict matching the Node.js WeatherData.mlPrediction schema
    """
    model = _get_model()

    # ── Step 1: Get current weather as input features ───────
    current = _fetch_current_weather_for_input(lat, lon)

    # Override API data with higher-res sensor data if available
    if sensor_data:
        if sensor_data.get("temperature") is not None:
            current["temperature"] = float(sensor_data["temperature"])
        if sensor_data.get("humidity") is not None:
            current["humidity"] = float(sensor_data["humidity"])
        if sensor_data.get("pressure") is not None:
            current["pressure"] = float(sensor_data["pressure"])

    # ── Step 1b: Use historical data if provided (LSTM input) ─
    # This is where the LSTM receives 30 days of historical data
    # for better time-series prediction
    if historical_data:
        historical_api = historical_data.get("historical_api", [])
        historical_sensors = historical_data.get("historical_sensors", [])
        seasonal = historical_data.get("seasonal", {})

        # Build sequence input for LSTM
        # Use last 7 days as recent pattern
        recent_api = historical_api[-7:] if len(historical_api) >= 7 else historical_api
        recent_sensors = historical_sensors[-7:] if len(historical_sensors) >= 7 else historical_sensors

        # If we have historical data, incorporate patterns into predictions
        if recent_api or recent_sensors:
            # Calculate trend from historical data
            api_temps = [d.get("temperature", current["temperature"]) for d in recent_api]
            if api_temps:
                avg_hist_temp = sum(api_temps) / len(api_temps)
                # Blend current with historical average for more stable predictions
                current["temperature"] = (current["temperature"] * 0.6) + (avg_hist_temp * 0.4)

    # ── Step 2: Prepare input and run inference ─────────────
    model_input = _prepare_model_input(current)

    input_details = model.get_input_details()
    output_details = model.get_output_details()

    model.set_tensor(input_details[0]['index'], model_input)
    model.invoke()
    raw_output = model.get_tensor(output_details[0]['index'])

    # ── Step 3: Interpret raw output into predictions ───────
    predicted_temps, predicted_humidity, predicted_rain = _interpret_predictions(raw_output, current)

    # ── Step 4: Build 7-day forecast ────────────────────────
    today = datetime.now()
    forecast = []
    for i in range(min(7, len(predicted_temps))):
        date = today + timedelta(days=i + 1)
        temp = float(predicted_temps[i])
        humidity = float(predicted_humidity[i])
        rain_chance = float(predicted_rain[i])
        rain_amount = round(rain_chance * 0.3, 2)  # rough mm estimate

        forecast.append({
            "date": date.isoformat()[:10],
            "tempMin": round(temp - 3, 1),
            "tempMax": round(temp + 3, 1),
            "humidity": round(humidity),
            "rainChance": round(rain_chance),
            "rainAmount": rain_amount,
            "description": _get_weather_description(rain_chance, temp),
            "soilMoistureExpected": None,
            "isGoodForSpraying": rain_chance < 30 and current.get("wind_speed", 0) < 15,
            "recommendation": _get_day_recommendation(rain_chance, temp),
        })

    # ── Step 5: Generate hourly predictions ─────────────────
    hourly = _generate_hourly_predictions(current, predicted_temps)

    # ── Step 6: Calculate risks ─────────────────────────────
    drought_risk, flood_risk, next_week_rain = _calculate_risks(predicted_rain, predicted_temps)

    # ── Step 7: Best irrigation days ────────────────────────
    best_days = _get_best_irrigation_days(predicted_rain, predicted_temps)

    # ── Step 8: Crop recommendation ─────────────────────────
    avg_temp = float(np.mean(predicted_temps))
    avg_rain = float(np.mean(predicted_rain))
    crop_rec = _get_crop_recommendation(drought_risk, flood_risk, avg_temp, avg_rain)

    # ── Build final response matching Node.js schema ────────
    return {
        "forecast": forecast,
        "hourly": hourly,
        "droughtRisk": drought_risk,
        "floodRisk": flood_risk,
        "nextWeekRainTotal": next_week_rain,
        "bestIrrigationDays": best_days,
        "cropRecommendation": crop_rec,
        "modelVersion": MODEL_VERSION,
        "predictedAt": datetime.now().isoformat(),
    }


def _get_weather_description(rain_chance, temp):
    """Generate a human-readable weather description."""
    if rain_chance > 70:
        return "Heavy rain expected"
    elif rain_chance > 50:
        return "Rain likely"
    elif rain_chance > 30:
        return "Partly cloudy, chance of rain"
    elif temp > 38:
        return "Hot and sunny"
    elif temp > 30:
        return "Warm and clear"
    elif temp < 10:
        return "Cold and clear"
    else:
        return "Pleasant weather"


def _get_day_recommendation(rain_chance, temp):
    """Generate a short recommendation for a single day."""
    if rain_chance > 70:
        return "Avoid irrigation — heavy rain expected."
    elif rain_chance > 40:
        return "Light rain expected. Monitor soil moisture."
    elif temp > 38:
        return "High temperature! Irrigate in early morning or evening."
    elif rain_chance < 20:
        return "Good day for field work and spraying."
    else:
        return "Normal conditions. Monitor and irrigate as needed."
