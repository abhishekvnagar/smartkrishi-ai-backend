"""
🌾 Crop Recommendation Service
==============================
ML-based crop recommendation using trained Random Forest model.

Features: N, P, K, temperature, humidity, pH, rainfall
Labels: 22 crops
"""

import os
import json
import numpy as np
from datetime import datetime

# ── Paths ─────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(BASE_DIR, "models")

MODEL_VERSION = "crop-rec-v2.0.0-ml"

# ── Load trained model ───────────────────────────────────────
_model = None
_label_encoder = None
_meta = None
_features = ["N", "P", "K", "temperature", "humidity", "pH", "rainfall"]

def _load_model():
    global _model, _label_encoder, _meta

    import joblib

    model_path = os.path.join(MODELS_DIR, "crop_rf_model.pkl")
    le_path = os.path.join(MODELS_DIR, "crop_label_encoder.pkl")
    meta_path = os.path.join(MODELS_DIR, "crop_model_meta.json")

    if not os.path.exists(model_path):
        print(f"[CROP] Model not found at {model_path}")
        print("[CROP] Run: python train_crop_model.py or use Colab notebook")
        return False

    _model = joblib.load(model_path)
    _label_encoder = joblib.load(le_path)

    if os.path.exists(meta_path):
        with open(meta_path) as f:
            _meta = json.load(f)

    print(f"[CROP] ML model loaded: {len(_label_encoder.classes_)} classes, "
          f"accuracy={_meta.get('test_accuracy', 'N/A')}")
    return True

# Model loads lazily on first call to recommend_crops()

# ── Crop database (for extra info not in ML model) ──────────
CROP_INFO = {
    "rice": {"waterRequirement": "High", "growingPeriod": "120-150 days", "profitPotential": 85, "marketDemand": "High", "season": ["kharif"], "soilType": ["clay", "loamy"], "pesticides": [{"name": "Fipronil", "dosage": "1ml/L", "applicationMethod": "Spray"}]},
    "wheat": {"waterRequirement": "Medium", "growingPeriod": "120-150 days", "profitPotential": 78, "marketDemand": "High", "season": ["rabi"], "soilType": ["loamy", "clay"], "pesticides": [{"name": "Imidacloprid", "dosage": "0.5ml/L", "applicationMethod": "Spray"}]},
    "maize": {"waterRequirement": "Medium", "growingPeriod": "90-120 days", "profitPotential": 70, "marketDemand": "Medium", "season": ["kharif", "zaid"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Carbaryl", "dosage": "2g/L", "applicationMethod": "Spray"}]},
    "cotton": {"waterRequirement": "Medium", "growingPeriod": "150-180 days", "profitPotential": 80, "marketDemand": "High", "season": ["kharif"], "soilType": ["loamy", "clay"], "pesticides": [{"name": "Acephate", "dosage": "1.5g/L", "applicationMethod": "Spray"}]},
    "chickpea": {"waterRequirement": "Low", "growingPeriod": "90-120 days", "profitPotential": 72, "marketDemand": "Medium", "season": ["rabi"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Dimethoate", "dosage": "1ml/L", "applicationMethod": "Spray"}]},
    "kidneybeans": {"waterRequirement": "Medium", "growingPeriod": "90-120 days", "profitPotential": 68, "marketDemand": "Medium", "season": ["kharif"], "soilType": ["loamy"], "pesticides": [{"name": "Mancozeb", "dosage": "2g/L", "applicationMethod": "Spray"}]},
    "pigeonpeas": {"waterRequirement": "Low", "growingPeriod": "150-180 days", "profitPotential": 65, "marketDemand": "Medium", "season": ["kharif"], "soilType": ["loamy", "clay"], "pesticides": [{"name": "Chlorpyrifos", "dosage": "2ml/L", "applicationMethod": "Spray"}]},
    "mothbeans": {"waterRequirement": "Low", "growingPeriod": "60-90 days", "profitPotential": 55, "marketDemand": "Low", "season": ["kharif", "zaid"], "soilType": ["sandy", "loamy"], "pesticides": []},
    "mungbean": {"waterRequirement": "Medium", "growingPeriod": "60-90 days", "profitPotential": 60, "marketDemand": "Medium", "season": ["kharif", "zaid"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Carbendazim", "dosage": "1g/L", "applicationMethod": "Spray"}]},
    "blackgram": {"waterRequirement": "Medium", "growingPeriod": "60-90 days", "profitPotential": 58, "marketDemand": "Medium", "season": ["kharif"], "soilType": ["loamy", "clay"], "pesticides": []},
    "lentil": {"waterRequirement": "Low", "growingPeriod": "90-120 days", "profitPotential": 62, "marketDemand": "Medium", "season": ["rabi"], "soilType": ["loamy"], "pesticides": []},
    "pomegranate": {"waterRequirement": "Low", "growingPeriod": "5-7 months", "profitPotential": 88, "marketDemand": "High", "season": ["kharif", "rabi"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Dimethoate", "dosage": "1ml/L", "applicationMethod": "Spray"}]},
    "banana": {"waterRequirement": "High", "growingPeriod": "10-12 months", "profitPotential": 82, "marketDemand": "High", "season": ["kharif", "zaid"], "soilType": ["loamy", "clay"], "pesticides": [{"name": "Carbofuran", "dosage": "3g/kg", "applicationMethod": "Soil application"}]},
    "mango": {"waterRequirement": "Medium", "growingPeriod": "3-5 years", "profitPotential": 90, "marketDemand": "Very High", "season": ["kharif"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Malathion", "dosage": "2ml/L", "applicationMethod": "Spray"}]},
    "grapes": {"waterRequirement": "Medium", "growingPeriod": "150-180 days", "profitPotential": 85, "marketDemand": "High", "season": ["rabi"], "soilType": ["loamy"], "pesticides": [{"name": "Mancozeb", "dosage": "2g/L", "applicationMethod": "Spray"}]},
    "watermelon": {"waterRequirement": "Medium", "growingPeriod": "80-100 days", "profitPotential": 75, "marketDemand": "High", "season": ["zaid"], "soilType": ["sandy", "loamy"], "pesticides": [{"name": "Thiamethoxam", "dosage": "0.3g/L", "applicationMethod": "Spray"}]},
    "muskmelon": {"waterRequirement": "Medium", "growingPeriod": "70-90 days", "profitPotential": 72, "marketDemand": "Medium", "season": ["zaid"], "soilType": ["sandy", "loamy"], "pesticides": []},
    "apple": {"waterRequirement": "Medium", "growingPeriod": "3-5 years", "profitPotential": 92, "marketDemand": "Very High", "season": ["rabi"], "soilType": ["loamy"], "pesticides": [{"name": "Captan", "dosage": "2g/L", "applicationMethod": "Spray"}]},
    "orange": {"waterRequirement": "Medium", "growingPeriod": "8-12 months", "profitPotential": 80, "marketDemand": "High", "season": ["kharif", "rabi"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Imidacloprid", "dosage": "0.5ml/L", "applicationMethod": "Spray"}]},
    "papaya": {"waterRequirement": "Medium", "growingPeriod": "6-9 months", "profitPotential": 78, "marketDemand": "High", "season": ["kharif", "zaid"], "soilType": ["loamy", "sandy"], "pesticides": [{"name": "Neem oil", "dosage": "5ml/L", "applicationMethod": "Spray"}]},
    "coconut": {"waterRequirement": "High", "growingPeriod": "6-12 months", "profitPotential": 70, "marketDemand": "Medium", "season": ["kharif"], "soilType": ["loamy", "sandy"], "pesticides": []},
    "jute": {"waterRequirement": "High", "growingPeriod": "120-150 days", "profitPotential": 55, "marketDemand": "Medium", "season": ["kharif"], "soilType": ["loamy", "clay"], "pesticides": []},
    "coffee": {"waterRequirement": "Medium", "growingPeriod": "3-4 years", "profitPotential": 88, "marketDemand": "High", "season": ["kharif"], "soilType": ["loamy"], "pesticides": [{"name": "Chlorpyrifos", "dosage": "2ml/L", "applicationMethod": "Spray"}]},
}

# Default NPK values (median from dataset) when user doesn't have NPK sensors
DEFAULT_NPK = {"N": 50, "P": 53, "K": 48}


def recommend_crops(conditions: dict) -> dict:
    """
    Recommend crops using trained ML model.

    Args:
        conditions: dict with soilMoisture, temperature, humidity, pH,
                    season, soilType, area, N, P, K, rainfall

    Returns:
        dict with crops list, reasoning, modelVersion, generatedAt
    """
    # Reload model if not loaded
    if _model is None:
        if not _load_model():
            return {
                "crops": [],
                "reasoning": "ML model not found. Train it first with: python train_crop_model.py",
                "modelVersion": MODEL_VERSION,
                "generatedAt": datetime.utcnow().isoformat(),
            }

    # Extract features
    temperature = conditions.get("temperature")
    humidity = conditions.get("humidity")
    soil_moisture = conditions.get("soilMoisture")
    soil_type = conditions.get("soilType", "loamy")
    season = conditions.get("season", "kharif")

    # NPK — use provided values or defaults (user doesn't have NPK sensors yet)
    N = conditions.get("N") or DEFAULT_NPK["N"]
    P = conditions.get("P") or DEFAULT_NPK["P"]
    K = conditions.get("K") or DEFAULT_NPK["K"]

    # pH — estimate from soil type if not provided
    pH = conditions.get("pH")
    if pH is None:
        pH_map = {"acidic": 5.5, "loamy": 6.5, "sandy": 6.0, "clay": 7.0, "chalky": 7.5, "peaty": 5.0, "silty": 6.5}
        pH = pH_map.get(soil_type, 6.5)

    # Rainfall — estimate from humidity if not provided
    rainfall = conditions.get("rainfall")
    if rainfall is None and humidity:
        rainfall = round(humidity * 1.5, 1)  # rough estimate
    elif rainfall is None:
        rainfall = 100

    # Use provided temperature/humidity or defaults
    if temperature is None:
        temperature = 25
    if humidity is None:
        humidity = 60

    # Build feature vector
    features = np.array([[N, P, K, temperature, humidity, pH, rainfall]])

    # Predict
    prediction = _model.predict(features)[0]
    probabilities = _model.predict_proba(features)[0]

    # Get top 5 predictions
    top5_idx = np.argsort(probabilities)[-5:][::-1]

    crops = []
    for idx in top5_idx:
        crop_name = _label_encoder.inverse_transform([idx])[0]
        confidence = round(probabilities[idx] * 100, 1)

        if confidence < 5:  # Skip very low confidence
            continue

        # Get extra info from database
        info = CROP_INFO.get(crop_name, {})

        crops.append({
            "name": crop_name.replace("_", " ").title(),
            "suitabilityScore": confidence,
            "profitPotential": info.get("profitPotential", 50),
            "waterRequirement": info.get("waterRequirement", "Medium"),
            "growingPeriod": info.get("growingPeriod", "Unknown"),
            "marketDemand": info.get("marketDemand", "Medium"),
            "soilType": info.get("soilType", []),
            "season": info.get("season", []),
            "tempRange": [round(temperature - 10, 1), round(temperature + 10, 1)],
            "humidityRange": [round(humidity - 20, 1), round(humidity + 20, 1)],
            "pesticides": info.get("pesticides", []),
        })

    # Generate reasoning
    reasoning = (
        f"ML model predicted best crops based on: "
        f"N={N}, P={P}, K={K}, temp={temperature}°C, "
        f"humidity={humidity}%, pH={pH}, rainfall={rainfall}mm. "
        f"Soil: {soil_type}, Season: {season}. "
        f"Model accuracy: {_meta.get('test_accuracy', 'N/A')*100 if _meta else 'N/A'}%."
    )

    return {
        "crops": crops,
        "reasoning": reasoning,
        "modelVersion": MODEL_VERSION,
        "generatedAt": datetime.utcnow().isoformat(),
    }
