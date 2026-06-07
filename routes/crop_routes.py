"""
🌾 Crop Recommendation Route
POST /predict/crop
Accepts environmental conditions → returns best crops for the farm

This is consumed by the Node.js backend's cropRecommendation.controller.js
"""

from flask import Blueprint, request
from services.crop_recommendation_service import recommend_crops

crop_bp = Blueprint("crop", __name__)


@crop_bp.route("/crop", methods=["POST"])
def predict_crop():
    """
    Recommend crops based on environmental conditions.

    Expected JSON body:
      - N              (float) — optional, Nitrogen (mg/kg), default 50
      - P              (float) — optional, Phosphorus (mg/kg), default 53
      - K              (float) — optional, Potassium (mg/kg), default 48
      - soilMoisture   (float) — optional, %
      - temperature    (float) — optional, °C
      - humidity       (float) — optional, %
      - pH             (float) — optional, soil pH
      - rainfall       (float) — optional, mm
      - season         (str)   — "kharif", "rabi", "zaid"
      - soilType       (str)   — "sandy", "clay", "loamy", etc.
      - area           (float) — optional, acres

    Returns JSON with crop recommendations.
    """

    data = request.get_json(silent=True)

    if not data:
        return {"success": False, "message": "Request body must be JSON."}, 400

    # Extract parameters
    conditions = {
        "N": data.get("N"),
        "P": data.get("P"),
        "K": data.get("K"),
        "soilMoisture": data.get("soilMoisture"),
        "temperature": data.get("temperature"),
        "humidity": data.get("humidity"),
        "pH": data.get("pH"),
        "rainfall": data.get("rainfall"),
        "season": data.get("season", "").lower(),
        "soilType": data.get("soilType", "").lower(),
        "area": data.get("area"),
    }

    # Validate: at least one environmental condition
    has_any = any([
        conditions["soilMoisture"],
        conditions["temperature"],
        conditions["humidity"],
        conditions["N"],
        conditions["P"],
        conditions["K"],
    ])
    if not has_any:
        return {
            "success": False,
            "message": "At least one environmental condition is required."
        }, 400

    try:
        result = recommend_crops(conditions)
        return {"success": True, "recommendation": result}, 200
    except Exception as e:
        return {"success": False, "message": str(e)}, 500
