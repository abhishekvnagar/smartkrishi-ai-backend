"""
🌿 Plant Disease Detection Route
POST /api/detect
Accepts a plant leaf image → returns disease info + treatment recommendations
"""

import os
import uuid
import json
from flask import Blueprint, request, current_app, jsonify
from services.plant_disease_service import predict_disease

detect_bp = Blueprint("detect", __name__)

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


@detect_bp.route("/detect", methods=["POST"])
def detect():
    """
    Detect plant disease from an uploaded image.

    Expected form-data:
      - image       (file)  — required, the plant leaf image
      - cropName    (text)  — optional, e.g. "Tomato"
      - growthStage (text)  — optional, e.g. "vegetative"

    Returns JSON matching the Node.js PlantDetection model schema.
    """

    # ── Validate image ──────────────────────────────────────
    if "image" not in request.files:
        return {"success": False, "message": "Please upload a plant image."}, 400

    file = request.files["image"]
    if file.filename == "":
        return {"success": False, "message": "No file selected."}, 400

    if not _allowed_file(file.filename):
        return {
            "success": False,
            "message": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        }, 400

    # ── Save image temporarily ──────────────────────────────
    ext = file.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(current_app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    # ── Get optional metadata ───────────────────────────────
    crop_name = request.form.get("cropName", "Unknown")
    growth_stage = request.form.get("growthStage", "unknown")

    try:
        # ── Run ML inference ────────────────────────────────
        result = predict_disease(filepath, crop_name, growth_stage)

        # DEBUG: verify types on the Python side before serialization
        pesticides = result.get("treatment", {}).get("pesticides", [])
        print(f"🐍 DEBUG pesticides type: {type(pesticides)}, value: {pesticides}")
        print(f"🐍 DEBUG full result (json): {json.dumps(result)}")

        return jsonify({"success": True, "detection": result}), 200

    except FileNotFoundError as e:
        return {"success": False, "message": str(e)}, 500
    except ValueError as e:
        return {"success": False, "message": str(e)}, 400
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"❌ PREDICTION ERROR: {str(e)}", flush=True)
        return {"success": False, "message": f"Prediction failed: {str(e)}"}, 500

    finally:
        # ── Cleanup temp file ───────────────────────────────
        if os.path.exists(filepath):
            os.remove(filepath)
