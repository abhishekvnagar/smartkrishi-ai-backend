# 🌿 SmartKrishi AI Backend (Flask ML Server)

## Overview

This is the ML server that powers all AI predictions for the SmartKrishi ecosystem. It runs as a separate Flask application and communicates with the main Node.js backend.

---

## 🗂️ Project Structure

```
aibackend/
├── app.py                    # Flask app entry point
├── requirements.txt          # Python dependencies
├── models/                   # ML model files (.tflite)
│   ├── plant_disease_model.tflite    # MobileNetV2 - Plant Disease
│   ├── weather_prediction_model.tflite # LSTM - Weather
│   ├── pest_yolo.tflite               # YOLOv8 - Pest Detection (placeholder)
│   └── class_names.json               # Disease class names
├── routes/                   # API endpoints
│   ├── detect_routes.py      # POST /api/detect - Plant disease
│   ├── recommend_routes.py  # POST /predict/weather - Weather
│   ├── pest_routes.py       # POST /predict/pest - Pest detection
│   ├── crop_routes.py       # POST /predict/crop - Crop recommendation
│   └── health_routes.py     # GET /health - Health check
├── services/                 # ML prediction logic
│   ├── plant_disease_service.py   # Leaf Doctor (MobileNetV2)
│   ├── weather_prediction_service.py # Purnea Rain Predictor (LSTM)
│   ├── crop_recommendation_service.py  # Crop Recommender
│   └── pest_service.py           # Pest Guardian (YOLO)
├── data/                    # Data storage (uploads, cache)
├── uploads/                 # Temporary image uploads
└── .env                     # Environment variables
```

---

## 🤖 ML Models

### 1. 🌦️ Weather Prediction (LSTM)
**File**: `models/weather_prediction_model.tflite`

| Property | Value |
|----------|-------|
| Architecture | LSTM (Long Short-Term Memory) |
| Input | Feature vector (temp, humidity, pressure, wind, cloud, rain) |
| Output | 7-day forecast, rain probability, pump recommendation |
| Version | v1.0.0 |

**Input to Model**:
```python
{
    "temperature": 28.5,      # Current temperature
    "humidity": 72,          # Current humidity
    "pressure": 1013,        # Barometric pressure
    "wind_speed": 12.6,      # Wind speed km/h
    "cloud_cover": 25,       # Cloud percentage
    "rain_1h": 0             # Recent rain
}
```

**Historical Data Support** (for better predictions):
```python
{
    "historical_api": [...],      # 30 days from OpenWeatherMap
    "historical_sensors": [...], # 30 days from ESP8266
    "seasonal": { "month": 5, "season": "pre_monsoon" }
}
```

---

### 2. 🌿 Plant Disease Detection (MobileNetV2)
**File**: `models/plant_disease_model.tflite`

| Property | Value |
|----------|-------|
| Architecture | MobileNetV2 (TensorFlow Lite) |
| Input | 224x224 RGB image |
| Output | Disease class, confidence, treatment |
| Classes | 38 plant diseases (PlantVillage dataset) |
| Version | plantvillage-v1.0.0 |

**Class Names** (`class_names.json`):
- Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Septoria Leaf Spot, Spider Mites, Target Spot, Yellow Leaf Curl Virus, and more...

---

### 3. 🐛 Pest Detection (YOLOv8)
**File**: `models/pest_yolo.tflite` (placeholder - needs training)

| Property | Value |
|----------|-------|
| Architecture | YOLOv8nano (TFLite) |
| Input | 640x640 RGB image |
| Output | Bounding boxes, pest classes, confidence |
| Status | **Stub** - Waiting for trained model |

**Expected Output**:
```python
{
    "detections": [
        {
            "pestName": "Locust",
            "confidence": 89.2,
            "boundingBox": {"x": 0.35, "y": 0.42, "width": 0.15, "height": 0.20},
            "severity": "high"
        }
    ]
}
```

---

### 4. 🌾 Crop Recommendation
**File**: `services/crop_recommendation_service.py` (Rule-based)

| Property | Value |
|----------|-------|
| Type | Rule-based + seasonal logic |
| Input | Temperature, humidity, soil moisture, season, soil type |
| Output | Top 5 suitable crops with scores |

---

## 📡 API Endpoints

### 1. Plant Disease Detection

```
POST /api/detect
Content-Type: multipart/form-data

Parameters:
- image: file (required) - Plant leaf image
- cropName: string (optional) - e.g. "Tomato"
- growthStage: string (optional) - e.g. "vegetative"

Response:
{
    "success": true,
    "detection": {
        "isHealthy": false,
        "confidence": 94.5,
        "topK": [...],
        "detectedIssue": {
            "name": "Leaf Blight",
            "type": "fungal",
            "severity": "moderate"
        },
        "treatment": {
            "pesticides": [...],
            "organicOptions": [...],
            "urgency": "within_week"
        },
        "model": { "name": "leaf_doctor", "version": "plantvillage-v1.0.0" }
    }
}
```

---

### 2. Weather Prediction

```
POST /predict/weather
Content-Type: application/json

Body:
{
    "lat": 25.5941,
    "lon": 85.1376,
    "farmerId": "optional_farmer_id",
    "sensorData": { "temperature": 27.5, "humidity": 78 },
    "historical_api": [...],    // Optional: 30 days
    "historical_sensors": [...], // Optional: 30 days
    "seasonal": { "month": 5, "season": "pre_monsoon" }
}

Response:
{
    "forecast": [
        { "date": "2026-05-12", "tempMin": 24, "tempMax": 31, "rainChance": 75, ... }
    ],
    "hourly": [...],
    "droughtRisk": "none",
    "floodRisk": "high",
    "nextWeekRainTotal": 380,
    "bestIrrigationDays": ["2026-05-16", "2026-05-17"],
    "pumpRecommendation": {
        "shouldBlockPump": true,
        "reason": "rain probability 92%",
        "rainProbability": 92
    },
    "modelVersion": "v1.0.0"
}
```

---

### 3. Pest Detection

```
POST /predict/pest
Content-Type: multipart/form-data

Parameters:
- image: file (required) - Image from ESP32-CAM

Response:
{
    "success": true,
    "detection": {
        "model": { "name": "pest_guardian", "version": "edge-ready-0.2" },
        "detections": [...],
        "summary": { "totalPests": 0, "overallSeverity": "none" },
        "pipeline": { ... }
    }
}
```

---

### 4. Crop Recommendation

```
POST /predict/crop
Content-Type: application/json

Body:
{
    "soilMoisture": 45,
    "temperature": 28,
    "humidity": 70,
    "season": "kharif",
    "soilType": "loamy",
    "area": 2.5
}

Response:
{
    "success": true,
    "recommendation": {
        "crops": [
            { "name": "Rice (Paddy)", "suitabilityScore": 92, ... },
            { "name": "Maize", "suitabilityScore": 85, ... }
        ],
        "reasoning": "Based on your conditions...",
        "modelVersion": "crop-rec-v1.0.0"
    }
}
```

---

## 🔧 Setup & Running

### 1. Install Dependencies

```bash
cd aibackend
pip install -r requirements.txt
```

### 2. Environment Variables (.env)

```env
# Server
PORT=5000
FLASK_DEBUG=1

# OpenWeatherMap (for weather predictions)
OPENWEATHER_API_KEY=your_api_key_here

# Allowed origins (comma-separated)
ALLOWED_ORIGINS=http://localhost:8000,http://localhost:3000
```

### 3. Run the Server

```bash
# Development
python app.py

# Production (with gunicorn)
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

### 4. Test Health

```
GET http://localhost:5000/health
```

---

## 🔄 Integration with Node.js Backend

The main backend communicates with this ML server:

```javascript
// backend/services/weather.service.js
const ML_MODEL_URL = process.env.ML_MODEL_URL || "http://localhost:5000";

const response = await axios.post(`${ML_MODEL_URL}/predict/weather`, {
    lat, lon, farmerId,
    historical_api: [...],  // Layer 1 data
    historical_sensors: [...], // Layer 2 data
    sensorData: { ... }
});
```

---

## 📊 Data Flow Summary

```
┌─────────────────────────────────────────────────────────────────────────┐
│                      NODE.JS BACKEND (Port 8000)                       │
├─────────────────────────────────────────────────────────────────────────┤
│                                                                         │
│   Request ─────────────┐                                              │
│   (lat, lon, farmerId)  │                                              │
│                          ▼                                              │
│   ┌──────────────────────────────────────────────────────────────┐    │
│   │  LAYER 1: OpenWeatherMap API     (Current + 5-day)          │    │
│   │  LAYER 2: ESP8266 Sensors         (Real-time readings)       │    │
│   │  LAYER 3: Send to Flask          (With 30-day history)       │    │
│   └──────────────────────────────────────────────────────────────┘    │
│                              │                                          │
│                              ▼                                          │
│                    ┌─────────────────────┐                            │
│                    │  FLASK ML SERVER     │                            │
│                    │    (Port 5000)       │                            │
│                    └─────────────────────┘                            │
│                              │                                          │
│         ┌────────────────────┼────────────────────┐                   │
│         ▼                    ▼                    ▼                    │
│   ┌───────────┐       ┌───────────┐       ┌───────────┐              │
│   │  Weather   │       │  Plant    │       │   Pest    │              │
│   │   LSTM     │       │ MobileNet │       │   YOLOv8  │              │
│   │  Model     │       │   V2      │       │    (stub) │              │
│   └───────────┘       └───────────┘       └───────────┘              │
│         │                    │                    │                  │
│         └────────────────────┼────────────────────┘                  │
│                              ▼                                          │
│                    ┌─────────────────────┐                            │
│                    │   UNIFIED OUTPUT    │                            │
│                    │   + Pump Override   │                            │
│                    │   + Treatments      │                            │
│                    │   + Crop Rec        │                            │
│                    └─────────────────────┘                            │
│                                                                         │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 🚀 Quick Start

```bash
# 1. Start ML Server
cd aibackend
python app.py

# 2. Test Plant Detection
curl -X POST http://localhost:5000/api/detect \
  -F "image=@/path/to/leaf.jpg"

# 3. Test Weather Prediction
curl -X POST http://localhost:5000/predict/weather \
  -H "Content-Type: application/json" \
  -d '{"lat": 25.5941, "lon": 85.1376}'

# 4. Test Crop Recommendation
curl -X POST http://localhost:5000/predict/crop \
  -H "Content-Type: application/json" \
  -d '{"temperature": 28, "humidity": 70, "season": "kharif"}'
```

---

## ✅ Status

| Service | Status | Model File |
|---------|--------|------------|
| Weather Prediction | ✅ Ready | `weather_prediction_model.tflite` |
| Plant Detection | ✅ Ready | `plant_disease_model.tflite` |
| Pest Detection | ✅ Ready (Simulation) | YOLO or simulation |
| Crop Recommendation | ✅ Ready | Rule-based service |

### Pest Detection - Two Modes

1. **With Trained Model**: Place `pest_yolo.tflite` in `models/` folder
2. **Simulation Mode**: Works out of box with simulated detections for testing

---

## 📝 Notes

- Plant disease model expects 224x224 images
- Weather model needs `.tflite` format
- Pest model placeholder - waiting for training data
- All endpoints return JSON with `success` field

---

**Built with ❤️ for Indian Agriculture**
*SmartKrishi AI - Precision Farming*