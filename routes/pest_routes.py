"""
🐛 Pest Guardian Route (YOLOv8)
================================
POST /predict/pest

Accepts a multipart/form-data image from ESP32-CAM and returns
bounding-box detections for agricultural pests.

This endpoint can work in two modes:
1. With trained YOLO model (production)
2. Simulation mode (testing without model)
"""

import os
import time
import uuid
import io
import hashlib
from collections import deque

import numpy as np
from PIL import Image, ImageOps
from flask import Blueprint, request, current_app, jsonify

# Import the pest detection service
import sys
sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from services.pest_detection_service import detect_pests

pest_bp = Blueprint("pest", __name__)

# Configuration
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp"}
MODEL_VERSION = "edge-ready-0.3"

# Temporal filter configuration
_temporal_window = deque(maxlen=5)
_last_frame_hash = None
_last_frame_time = 0.0

# Quality thresholds
CONF_BASE = float(os.getenv("PEST_CONF_THRESHOLD", "0.40"))
TEMPORAL_MIN_POSITIVE = int(os.getenv("PEST_TEMPORAL_MIN_POSITIVE", "3"))


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _frame_hash(image_bytes):
    return hashlib.sha1(image_bytes).hexdigest()


def _quality_flags(img):
    """Compute quality/edge-case hints from a single frame."""
    gray = np.array(ImageOps.grayscale(img), dtype=np.uint8)

    mean_intensity = float(np.mean(gray))
    std_intensity = float(np.std(gray))

    # Blur proxy via gradient variance
    gy, gx = np.gradient(gray.astype(np.float32))
    grad_var = float(np.var(np.abs(gx) + np.abs(gy)))

    glare_ratio = float(np.mean(gray >= 240))
    dark_ratio = float(np.mean(gray <= 20))

    return {
        "isTooDark": mean_intensity < 40 or dark_ratio > 0.45,
        "isTooBright": mean_intensity > 220 or glare_ratio > 0.35,
        "isLowContrast": std_intensity < 22,
        "isBlurry": grad_var < 130,
        "glareRatio": round(glare_ratio, 4),
        "meanIntensity": round(mean_intensity, 2),
        "contrastStdDev": round(std_intensity, 2),
    }


def _adaptive_conf(quality):
    """Lower confidence slightly in hard-light conditions."""
    conf = CONF_BASE
    if quality["isTooDark"] or quality["isLowContrast"]:
        conf = max(0.25, conf - 0.08)
    if quality["isTooBright"] and quality["glareRatio"] > 0.4:
        conf = min(0.7, conf + 0.05)
    return round(conf, 2)


def _update_temporal_filter(positive_detection):
    """Update temporal filter for frame consistency."""
    global _temporal_window
    _temporal_window.append(1 if positive_detection else 0)
    positive_count = int(sum(_temporal_window))
    return {
        "windowSize": _temporal_window.maxlen,
        "filled": len(_temporal_window),
        "positiveFrames": positive_count,
        "minPositiveRequired": TEMPORAL_MIN_POSITIVE,
        "isConfirmed": len(_temporal_window) == _temporal_window.maxlen and positive_count >= TEMPORAL_MIN_POSITIVE,
    }


def _stream_health(frame_hash):
    """Check if stream is healthy (not frozen)."""
    global _last_frame_hash, _last_frame_time
    now = time.time()
    frozen = _last_frame_hash == frame_hash and (now - _last_frame_time) > 2.5
    _last_frame_hash = frame_hash
    _last_frame_time = now
    return {
        "streamMode": "single_frame_upload",
        "isFrozen": frozen,
        "lastFrameAt": int(now),
    }


@pest_bp.route("/predict/pest", methods=["POST"])
def predict_pest():
    """
    Detect pests in an image from ESP32-CAM.

    Expected form-data:
      - image       (file)  — required, pest/insect image
      - deviceId    (text)  — optional, ESP32-CAM device ID
      - resolution  (text)  — optional, e.g. "640x480"

    Returns JSON with pest detections, summary, and automatic actions.
    """
    started_at = time.time()

    # ── Validate image ──────────────────────────────────────
    if "image" not in request.files:
        return jsonify({
            "success": False,
            "message": "Please upload an 'image' field (multipart/form-data)."
        }), 400

    image = request.files["image"]
    if not image.filename or not _allowed_file(image.filename):
        return jsonify({
            "success": False,
            "message": f"Invalid file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"
        }), 400

    # ── Save temporarily ─────────────────────────────────────
    ext = image.filename.rsplit(".", 1)[1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(current_app.config["UPLOAD_FOLDER"], unique_name)

    try:
        # Read all bytes first, then write directly
        image_bytes = image.read()
        with open(filepath, "wb") as f:
            f.write(image_bytes)
    except Exception as e:
        return jsonify({
            "success": False,
            "message": f"Failed to save image: {str(e)}"
        }), 400

    # ── Get device metadata ───────────────────────────────────
    device_info = {
        "deviceId": request.form.get("deviceId"),
        "resolution": request.form.get("resolution", "640x480")
    }

    try:
        # Load image for quality analysis
        img = Image.open(filepath).convert("RGB")

        # Run quality checks
        quality = _quality_flags(img)

        # Check if frame is frozen
        stream = _stream_health(_frame_hash(image_bytes))

        # Update temporal filter based on detection
        # (will be updated after detection)

        # Run pest detection
        result = detect_pests(filepath, device_info)

        # Apply adaptive confidence threshold
        if result.get("detections"):
            adaptive_conf = _adaptive_conf(quality)

            # Filter detections by adaptive threshold
            filtered_detections = [
                d for d in result["detections"]
                if d["confidence"] >= (adaptive_conf * 100)
            ]

            result["detections"] = filtered_detections

            # Update summary
            if filtered_detections:
                result["summary"]["totalPestsDetected"] = len(filtered_detections)
                result["summary"]["overallSeverity"] = max(
                    [d.get("severity", "medium") for d in filtered_detections],
                    key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, 0)
                )
                # Update temporal filter
                temporal = _update_temporal_filter(True)
            else:
                temporal = _update_temporal_filter(False)
        else:
            temporal = _update_temporal_filter(False)

        # Build pipeline metadata
        pipeline = {
            "adaptiveConfidence": _adaptive_conf(quality),
            "qualityFlags": quality,
            "temporalFilter": temporal,
            "stream": stream,
        }

        if result.get("simulation"):
            pipeline["notes"] = [
                "Running in simulation mode - add trained YOLO model for production",
                "Temporal filter is active (3/5 positive frames required)",
                "Adaptive confidence applied using brightness/contrast checks"
            ]
        else:
            pipeline["notes"] = [
                "YOLO model loaded successfully",
                "Temporal filter is active",
                "Adaptive confidence applied"
            ]

        # Build final response
        response = {
            "success": True,
            "detection": {
                "model": result.get("model", {
                    "name": "pest_guardian",
                    "version": MODEL_VERSION,
                    "backbone": "YOLOv8n",
                    "inputSize": "640x640"
                }),
                "detections": result.get("detections", []),
                "summary": result.get("summary", {
                    "totalPestsDetected": 0,
                    "uniquePests": 0,
                    "overallSeverity": "none"
                }),
                "pipeline": pipeline,
                "actions": result.get("actions", {}),
                "inferenceTimeMs": result.get("inferenceTimeMs", int((time.time() - started_at) * 1000))
            }
        }

        # Add warning if simulation mode
        if result.get("simulation"):
            response["warning"] = "Running in simulation mode. Add trained YOLO model at models/pest_yolo.tflite for production."

        return jsonify(response), 200

    except Exception as e:
        import traceback
        traceback.print_exc()
        return jsonify({
            "success": False,
            "message": f"Pest detection failed: {str(e)}"
        }), 500

    finally:
        # Cleanup temp file
        if os.path.exists(filepath):
            os.remove(filepath)


@pest_bp.route("/predict/pest/stats", methods=["GET"])
def pest_stats():
    """Get pest detection statistics and available pest classes."""
    from services.pest_detection_service import PEST_CLASSES, SEVERITY_MAP

    return jsonify({
        "success": True,
        "pestClasses": PEST_CLASSES,
        "severityMap": SEVERITY_MAP,
        "modelVersion": MODEL_VERSION
    }), 200


@pest_bp.route("/predict/pest/reset-filter", methods=["POST"])
def reset_temporal_filter():
    """Reset the temporal filter - useful for testing."""
    global _temporal_window
    _temporal_window.clear()
    return jsonify({
        "success": true,
        "message": "Temporal filter reset"
    }), 200