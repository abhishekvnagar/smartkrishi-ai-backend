"""
🌿 SmartKrishiAI — Flask AI Backend
====================================
ML models served via REST API:
  1. POST /api/detect          → Plant Disease Detection  (CNN image classifier)
  2. POST /predict/weather     → Weather Prediction       (LSTM forecaster)
  3. POST /predict/pest        → Pest Guardian            (YOLO object detection)

This server is consumed by the Node.js backend at http://localhost:8000
"""

import os
from flask import Flask
from flask_cors import CORS
from dotenv import load_dotenv

# ── Load environment variables ──────────────────────────────
load_dotenv()

# ── Create Flask app ────────────────────────────────────────
app = Flask(__name__)

# ── CORS Configuration ─────────────────────────────────────
allowed_origins = os.getenv("ALLOWED_ORIGINS", "http://localhost:8000").split(",")
CORS(app, origins=allowed_origins, supports_credentials=True)

# ── Upload config ──────────────────────────────────────────
UPLOAD_FOLDER = os.path.join(os.path.dirname(__file__), "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16 MB max upload

# ── Register Blueprints (routes) ───────────────────────────
from routes.detect_routes import detect_bp
from routes.recommend_routes import weather_bp
from routes.health_routes import health_bp
from routes.pest_routes import pest_bp
from routes.crop_routes import crop_bp

app.register_blueprint(health_bp)
app.register_blueprint(detect_bp, url_prefix="/api")
app.register_blueprint(weather_bp)  # no prefix — path is /predict/weather
app.register_blueprint(pest_bp)     # no prefix — path is /predict/pest
app.register_blueprint(crop_bp, url_prefix="/predict")  # /predict/crop


# ── Global Error Handlers ──────────────────────────────────
@app.errorhandler(413)
def too_large(e):
    return {"success": False, "message": "File too large. Maximum size is 16 MB."}, 413


@app.errorhandler(404)
def not_found(e):
    return {"success": False, "message": "Route not found."}, 404


@app.errorhandler(500)
def internal_error(e):
    return {"success": False, "message": "Internal server error."}, 500


# ── Debug Route (Render diagnostics) ───────────────────────
@app.route("/debug", methods=["GET"])
def debug():
    """Check if all files and dependencies are available."""
    import os

    model_path = os.path.join(os.path.dirname(__file__), "models", "plant_disease_model.tflite")
    class_path = os.path.join(os.path.dirname(__file__), "models", "class_names.json")
    models_dir = os.path.join(os.path.dirname(__file__), "models")

    # Check what files exist in models/
    models_contents = []
    if os.path.exists(models_dir):
        models_contents = os.listdir(models_dir)

    # Check dependencies
    deps = {}

    try:
        from ai_edge_litert.interpreter import Interpreter
        deps["ai_edge_litert"] = "✅ Installed"
    except ImportError as e:
        deps["ai_edge_litert"] = f"❌ {str(e)}"

    try:
        import numpy as np
        deps["numpy"] = f"✅ {np.__version__}"
    except ImportError as e:
        deps["numpy"] = f"❌ {str(e)}"

    try:
        from PIL import Image
        deps["Pillow"] = "✅ Installed"
    except ImportError as e:
        deps["Pillow"] = f"❌ {str(e)}"

    return {
        "model_file_exists": os.path.exists(model_path),
        "model_file_size": f"{os.path.getsize(model_path) / 1024 / 1024:.1f} MB" if os.path.exists(model_path) else "FILE NOT FOUND",
        "class_names_exists": os.path.exists(class_path),
        "models_folder_contents": models_contents,
        "dependencies": deps,
        "python_version": os.popen("python --version").read().strip(),
    }


# ── Run ─────────────────────────────────────────────────────
if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    debug = os.getenv("FLASK_DEBUG", "0") == "1"
    print(f"\n🌿 SmartKrishiAI ML Server starting on http://localhost:{port}")
    print(f"📡 Health:              http://localhost:{port}/health")
    print(f"🔬 Plant Detection:     POST http://localhost:{port}/api/detect")
    print(f"🌦️  Weather Prediction:  POST http://localhost:{port}/predict/weather")
    print(f"🐛 Pest Detection:      POST http://localhost:{port}/predict/pest\n")
    app.run(host="0.0.0.0", port=port, debug=debug)
