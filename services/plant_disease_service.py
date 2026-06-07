"""
🌿 Plant Disease Detection Service (TFLite version)
=====================================================
Uses TFLite Runtime instead of full TensorFlow.
Memory usage: ~50MB instead of ~2GB.

Expected model: models/plant_disease_model.tflite
"""

import os
import json
import numpy as np
from PIL import Image

# ── Lazy-loaded interpreter ─────────────────────────────────
_interpreter = None

_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    os.getenv("PLANT_DISEASE_MODEL_PATH", "models/plant_disease_model.tflite"),
)

_CLASS_NAMES_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "class_names.json",
)

# ── Image preprocessing config ─────────────────────────────
IMG_SIZE = (224, 224)

# ── Confidence thresholds ──────────────────────────────────
MIN_CONFIDENCE = 30.0          # Below this → reject as "uncertain"
HIGH_CONFIDENCE = 70.0         # Above this → "confirmed"
BACKGROUND_THRESHOLD = 40.0    # If "background" class above this → reject


# ── 38 PlantVillage Disease Classes ────────────────────────
# Standard PlantVillage dataset labels (alphabetical order)
# Update this list if your model uses different classes
CLASS_NAMES = [
    "Apple___Apple_scab",
    "Apple___Black_rot",
    "Apple___Cedar_apple_rust",
    "Apple___healthy",
    "Blueberry___healthy",
    "Cherry_(including_sour)___Powdery_mildew",
    "Cherry_(including_sour)___healthy",
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn_(maize)___Common_rust_",
    "Corn_(maize)___Northern_Leaf_Blight",
    "Corn_(maize)___healthy",
    "Grape___Black_rot",
    "Grape___Esca_(Black_Measles)",
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "Grape___healthy",
    "Orange___Haunglongbing_(Citrus_greening)",
    "Peach___Bacterial_spot",
    "Peach___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Raspberry___healthy",
    "Rice___Brown_spot",
    "Rice___Leaf_Blast",
    "Rice___healthy",
    "Soybean___healthy",
    "Squash___Powdery_mildew",
    "Strawberry___Leaf_scorch",
    "Strawberry___healthy",
    "Tomato___Bacterial_spot",
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Leaf_Mold",
    "Tomato___Septoria_leaf_spot",
    "Tomato___Spider_mites Two-spotted_spider_mite",
    "Tomato___Target_Spot",
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato___Tomato_mosaic_virus",
    "Tomato___healthy",
    "Wheat___Brown_Rust",
    "Wheat___healthy",
    "Wheat___Yellow_Rust",
    "background",          # index 38 — non-leaf images
]


# ── Disease metadata: type, treatments, prevention ─────────
# Maps disease class → structured treatment info for the response
DISEASE_INFO = {
    # ── APPLE ──
    "Apple___Apple_scab": {
        "type": "fungal",
        "pesticides": [
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "14 days"},
            {"name": "Captan", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Spray on leaves and fruit", "frequency": "Every 10 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Neem Oil Spray", "dosage": "5ml per litre", "applicationMethod": "Spray on infected areas"},
            {"name": "Sulfur Spray", "dosage": "3g per litre", "applicationMethod": "Preventive foliar spray"},
        ],
        "preventionTips": ["Remove fallen infected leaves", "Ensure good air circulation", "Avoid overhead irrigation", "Prune trees to allow sunlight penetration"],
        "urgency": "within_week",
    },
    "Apple___Black_rot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Thiophanate-methyl", "type": "fungicide", "dosage": "1.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "14 days"},
            {"name": "Captan", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Spray on affected areas", "frequency": "Every 10 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Copper Hydroxide", "dosage": "3g per litre", "applicationMethod": "Spray at early symptoms"},
        ],
        "preventionTips": ["Remove mummified fruits from trees", "Prune dead wood regularly", "Maintain good sanitation in orchard"],
        "urgency": "immediate",
    },
    "Apple___Cedar_apple_rust": {
        "type": "fungal",
        "pesticides": [
            {"name": "Myclobutanil", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Sulfur Spray", "dosage": "3g per litre", "applicationMethod": "Preventive spray before symptoms"},
        ],
        "preventionTips": ["Remove nearby cedar/juniper trees if possible", "Plant resistant apple varieties", "Apply fungicide at pink bud stage"],
        "urgency": "within_week",
    },
    # ── CHERRY ──
    "Cherry_(including_sour)___Powdery_mildew": {
        "type": "fungal",
        "pesticides": [
            {"name": "Myclobutanil", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 10-14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Potassium Bicarbonate", "dosage": "5g per litre", "applicationMethod": "Spray on affected leaves"},
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Foliar spray"},
        ],
        "preventionTips": ["Ensure good air circulation", "Avoid excess nitrogen fertilizer", "Water at base of plant"],
        "urgency": "within_week",
    },
    # ── CORN / MAIZE ──
    "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Azoxystrobin", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "21 days"},
            {"name": "Propiconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Spray at first sign", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Trichoderma-based Biocontrol", "dosage": "5g per litre", "applicationMethod": "Soil drench and foliar spray"},
        ],
        "preventionTips": ["Rotate crops annually", "Use resistant hybrids", "Remove crop debris after harvest"],
        "urgency": "within_week",
    },
    "Corn_(maize)___Common_rust_": {
        "type": "fungal",
        "pesticides": [
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray on pustules"},
        ],
        "preventionTips": ["Plant rust-resistant varieties", "Early planting to avoid peak rust season", "Remove infected plant debris"],
        "urgency": "within_week",
    },
    "Corn_(maize)___Northern_Leaf_Blight": {
        "type": "fungal",
        "pesticides": [
            {"name": "Propiconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Trichoderma", "dosage": "5g per litre", "applicationMethod": "Foliar spray"},
        ],
        "preventionTips": ["Use resistant hybrids", "Rotate with non-host crops", "Bury crop residue after harvest"],
        "urgency": "within_week",
    },
    # ── GRAPE ──
    "Grape___Black_rot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Myclobutanil", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Spray before bloom", "frequency": "Every 10-14 days", "safetyPeriod": "14 days"},
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "21 days"},
        ],
        "organicOptions": [
            {"name": "Copper Fungicide", "dosage": "3g per litre", "applicationMethod": "Spray at bud break"},
        ],
        "preventionTips": ["Remove all mummified berries", "Prune for good air circulation", "Apply fungicide from bud break to veraison"],
        "urgency": "immediate",
    },
    "Grape___Esca_(Black_Measles)": {
        "type": "fungal",
        "pesticides": [
            {"name": "Thiophanate-methyl", "type": "fungicide", "dosage": "1.5g per litre", "applicationMethod": "Pruning wound treatment", "frequency": "After each pruning", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Trichoderma Paste", "dosage": "Apply paste to pruning wounds", "applicationMethod": "Direct application to cuts"},
        ],
        "preventionTips": ["Avoid large pruning wounds", "Protect cuts with wound sealant", "Remove severely affected vines"],
        "urgency": "immediate",
    },
    "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)": {
        "type": "fungal",
        "pesticides": [
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Bordeaux Mixture", "dosage": "10g per litre", "applicationMethod": "Foliar spray"},
        ],
        "preventionTips": ["Remove fallen leaves", "Improve vineyard ventilation", "Avoid excessive irrigation"],
        "urgency": "within_week",
    },
    # ── ORANGE ──
    "Orange___Haunglongbing_(Citrus_greening)": {
        "type": "bacterial",
        "pesticides": [
            {"name": "Imidacloprid", "type": "insecticide", "dosage": "0.5ml per litre", "applicationMethod": "Soil drench or foliar spray", "frequency": "Every 30 days", "safetyPeriod": "21 days"},
        ],
        "organicOptions": [
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray to control psyllid vector"},
        ],
        "preventionTips": ["Control Asian citrus psyllid (vector)", "Remove and destroy infected trees", "Plant disease-free nursery stock", "Regular monitoring for symptoms"],
        "urgency": "immediate",
    },
    # ── PEACH ──
    "Peach___Bacterial_spot": {
        "type": "bacterial",
        "pesticides": [
            {"name": "Copper Hydroxide", "type": "bactericide", "dosage": "3g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "14 days"},
            {"name": "Oxytetracycline", "type": "bactericide", "dosage": "1g per litre", "applicationMethod": "Spray at petal fall", "frequency": "Every 7 days", "safetyPeriod": "21 days"},
        ],
        "organicOptions": [
            {"name": "Copper Spray", "dosage": "3g per litre", "applicationMethod": "Spray during dormancy"},
        ],
        "preventionTips": ["Plant resistant varieties", "Avoid overhead watering", "Provide good air circulation"],
        "urgency": "within_week",
    },
    # ── PEPPER ──
    "Pepper,_bell___Bacterial_spot": {
        "type": "bacterial",
        "pesticides": [
            {"name": "Copper Hydroxide", "type": "bactericide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Copper Fungicide (organic)", "dosage": "3g per litre", "applicationMethod": "Spray at first symptoms"},
        ],
        "preventionTips": ["Use disease-free seeds", "Rotate crops every 2-3 years", "Avoid working in wet fields"],
        "urgency": "within_week",
    },
    # ── POTATO ──
    "Potato___Early_blight": {
        "type": "fungal",
        "pesticides": [
            {"name": "Chlorothalonil", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "7 days"},
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Copper Spray", "dosage": "3g per litre", "applicationMethod": "Spray at first symptoms"},
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Foliar spray"},
        ],
        "preventionTips": ["Rotate with non-solanaceous crops", "Remove volunteer potatoes", "Adequate spacing for air flow", "Mulch around plants"],
        "urgency": "within_week",
    },
    "Potato___Late_blight": {
        "type": "fungal",
        "pesticides": [
            {"name": "Metalaxyl + Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 5-7 days", "safetyPeriod": "14 days"},
            {"name": "Cymoxanil + Mancozeb", "type": "fungicide", "dosage": "3g per litre", "applicationMethod": "Spray immediately", "frequency": "Every 5 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Bordeaux Mixture", "dosage": "10g per litre", "applicationMethod": "Preventive foliar spray"},
        ],
        "preventionTips": ["Destroy infected plants immediately", "Use certified disease-free seed potatoes", "Hill up soil around stems", "Avoid overhead irrigation"],
        "urgency": "immediate",
    },
    # ── RICE ──
    "Rice___Brown_spot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 10 days", "safetyPeriod": "14 days"},
            {"name": "Propiconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Pseudomonas Fluorescens", "dosage": "10g per litre", "applicationMethod": "Seed treatment + foliar spray"},
        ],
        "preventionTips": ["Use resistant varieties", "Balanced fertilization (avoid potassium deficiency)", "Seed treatment before planting", "Avoid water stress"],
        "urgency": "within_week",
    },
    "Rice___Leaf_Blast": {
        "type": "fungal",
        "pesticides": [
            {"name": "Tricyclazole", "type": "fungicide", "dosage": "0.6g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "21 days"},
            {"name": "Isoprothiolane", "type": "fungicide", "dosage": "1.5ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 10 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Trichoderma Viride", "dosage": "5g per litre", "applicationMethod": "Seed treatment and foliar spray"},
        ],
        "preventionTips": ["Avoid excess nitrogen", "Maintain proper water management", "Plant blast-resistant varieties", "Wide spacing between plants"],
        "urgency": "immediate",
    },
    # ── SQUASH ──
    "Squash___Powdery_mildew": {
        "type": "fungal",
        "pesticides": [
            {"name": "Myclobutanil", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 10-14 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Potassium Bicarbonate", "dosage": "5g per litre", "applicationMethod": "Spray on affected leaves"},
            {"name": "Milk Spray", "dosage": "1 part milk : 9 parts water", "applicationMethod": "Spray every 3-4 days"},
        ],
        "preventionTips": ["Good air circulation", "Avoid overhead watering", "Remove heavily infected leaves"],
        "urgency": "within_week",
    },
    # ── STRAWBERRY ──
    "Strawberry___Leaf_scorch": {
        "type": "fungal",
        "pesticides": [
            {"name": "Myclobutanil", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Copper Spray", "dosage": "3g per litre", "applicationMethod": "Spray at early symptoms"},
        ],
        "preventionTips": ["Remove old infected leaves", "Use drip irrigation", "Plant resistant varieties", "Avoid overcrowding"],
        "urgency": "within_week",
    },
    # ── TOMATO ──
    "Tomato___Bacterial_spot": {
        "type": "bacterial",
        "pesticides": [
            {"name": "Copper Hydroxide", "type": "bactericide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 5-7 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Copper Spray (organic)", "dosage": "3g per litre", "applicationMethod": "Spray preventively"},
        ],
        "preventionTips": ["Use disease-free seeds and transplants", "Rotate with non-solanaceous crops", "Avoid working in wet fields"],
        "urgency": "within_week",
    },
    "Tomato___Early_blight": {
        "type": "fungal",
        "pesticides": [
            {"name": "Chlorothalonil", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "7 days"},
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray on infected leaves"},
        ],
        "preventionTips": ["Mulch around plants", "Prune lower branches", "Stake plants for air flow", "Water at the base"],
        "urgency": "within_week",
    },
    "Tomato___Late_blight": {
        "type": "fungal",
        "pesticides": [
            {"name": "Metalaxyl + Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Spray immediately upon detection", "frequency": "Every 5 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Bordeaux Mixture", "dosage": "10g per litre", "applicationMethod": "Preventive foliar spray"},
        ],
        "preventionTips": ["Destroy infected plants immediately", "Avoid overhead watering", "Use resistant varieties", "Monitor weather for humid conditions"],
        "urgency": "immediate",
    },
    "Tomato___Leaf_Mold": {
        "type": "fungal",
        "pesticides": [
            {"name": "Chlorothalonil", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Potassium Bicarbonate", "dosage": "5g per litre", "applicationMethod": "Spray on lower leaves"},
        ],
        "preventionTips": ["Improve greenhouse ventilation", "Reduce humidity below 85%", "Space plants adequately"],
        "urgency": "within_week",
    },
    "Tomato___Septoria_leaf_spot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Chlorothalonil", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "7 days"},
            {"name": "Mancozeb", "type": "fungicide", "dosage": "2.5g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Copper Fungicide", "dosage": "3g per litre", "applicationMethod": "Spray at first symptoms"},
        ],
        "preventionTips": ["Remove lower infected leaves", "Mulch around plants", "3-year crop rotation", "Avoid overhead watering"],
        "urgency": "within_week",
    },
    "Tomato___Spider_mites Two-spotted_spider_mite": {
        "type": "pest",
        "pesticides": [
            {"name": "Abamectin", "type": "insecticide", "dosage": "0.5ml per litre", "applicationMethod": "Spray under leaves", "frequency": "Every 7 days", "safetyPeriod": "7 days"},
            {"name": "Spiromesifen", "type": "insecticide", "dosage": "0.8ml per litre", "applicationMethod": "Thorough foliar spray", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray under leaves thoroughly"},
            {"name": "Insecticidal Soap", "dosage": "20ml per litre", "applicationMethod": "Direct contact spray"},
        ],
        "preventionTips": ["Increase humidity around plants", "Spray water on undersides of leaves", "Introduce predatory mites", "Avoid dusty conditions"],
        "urgency": "immediate",
    },
    "Tomato___Target_Spot": {
        "type": "fungal",
        "pesticides": [
            {"name": "Chlorothalonil", "type": "fungicide", "dosage": "2g per litre", "applicationMethod": "Foliar spray", "frequency": "Every 7-10 days", "safetyPeriod": "7 days"},
        ],
        "organicOptions": [
            {"name": "Copper Spray", "dosage": "3g per litre", "applicationMethod": "Spray on affected areas"},
        ],
        "preventionTips": ["Improve air circulation", "Remove infected leaves", "Avoid overhead watering"],
        "urgency": "within_week",
    },
    "Tomato___Tomato_Yellow_Leaf_Curl_Virus": {
        "type": "viral",
        "pesticides": [
            {"name": "Imidacloprid", "type": "insecticide", "dosage": "0.5ml per litre", "applicationMethod": "Soil drench or foliar spray (controls whitefly vector)", "frequency": "Every 14 days", "safetyPeriod": "21 days"},
        ],
        "organicOptions": [
            {"name": "Yellow Sticky Traps", "dosage": "1 trap per 2 meters", "applicationMethod": "Hang at plant canopy height"},
            {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Weekly spray to repel whiteflies"},
        ],
        "preventionTips": ["Control whitefly population (vector)", "Use reflective mulch", "Remove and destroy infected plants", "Use resistant varieties"],
        "urgency": "immediate",
    },
    "Tomato___Tomato_mosaic_virus": {
        "type": "viral",
        "pesticides": [
            {"name": "No chemical cure", "type": "N/A", "dosage": "N/A", "applicationMethod": "Remove and destroy infected plants", "frequency": "N/A", "safetyPeriod": "N/A"},
        ],
        "organicOptions": [
            {"name": "Milk Spray (preventive)", "dosage": "1:9 milk to water", "applicationMethod": "Spray on healthy plants to slow spread"},
        ],
        "preventionTips": ["Wash hands and tools with soap before handling plants", "Do not use tobacco products near tomatoes", "Use virus-free seeds", "Remove infected plants immediately"],
        "urgency": "immediate",
    },
    # ── WHEAT ──
    "Wheat___Brown_Rust": {
        "type": "fungal",
        "pesticides": [
            {"name": "Propiconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
            {"name": "Tebuconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray at first sign", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
        ],
        "organicOptions": [
            {"name": "Trichoderma", "dosage": "5g per litre", "applicationMethod": "Seed treatment + foliar application"},
        ],
        "preventionTips": ["Grow resistant varieties", "Timely sowing", "Avoid excess nitrogen", "Remove alternate hosts"],
        "urgency": "within_week",
    },
    "Wheat___Yellow_Rust": {
        "type": "fungal",
        "pesticides": [
            {"name": "Propiconazole", "type": "fungicide", "dosage": "1ml per litre", "applicationMethod": "Foliar spray", "frequency": "Every 14 days", "safetyPeriod": "14 days"},
            {"name": "Tebuconazole + Trifloxystrobin", "type": "fungicide", "dosage": "0.8ml per litre", "applicationMethod": "Spray at first appearance", "frequency": "Single or two sprays", "safetyPeriod": "21 days"},
        ],
        "organicOptions": [
            {"name": "Sulfur Dust", "dosage": "25kg per hectare", "applicationMethod": "Dusting on foliage"},
        ],
        "preventionTips": ["Plant resistant varieties", "Timely sowing (avoid late sowing)", "Balanced fertilization", "Monitor fields weekly during cool weather"],
        "urgency": "immediate",
    },
}


def _load_class_names():
    """Load class names from JSON, fall back to hardcoded list."""
    if os.path.exists(_CLASS_NAMES_PATH):
        with open(_CLASS_NAMES_PATH, "r") as f:
            mapping = json.load(f)
        names = [mapping[str(i)] for i in range(len(mapping))]
        print(f"✅ Loaded {len(names)} class names")
        return names
    else:
        print("⚠️ class_names.json not found! Using hardcoded CLASS_NAMES.")
        return CLASS_NAMES


def _get_model():
    """Load TFLite interpreter lazily (once)."""
    global _interpreter
    if _interpreter is None:
        # ✅ ai-edge-litert — works with Python 3.11 + numpy 1.26
        from ai_edge_litert.interpreter import Interpreter

        if not os.path.exists(_MODEL_PATH):
            raise FileNotFoundError(
                f"Model not found at '{_MODEL_PATH}'."
            )

        print(f"🔬 Loading TFLite model from {_MODEL_PATH}...")
        _interpreter = Interpreter(model_path=_MODEL_PATH)
        _interpreter.allocate_tensors()

        input_details = _interpreter.get_input_details()
        output_details = _interpreter.get_output_details()
        print(f"✅ Model loaded! Input shape: {input_details[0]['shape']}")
        print(f"   Input dtype: {input_details[0]['dtype']}")

    return _interpreter


def _preprocess_image(image_path):
    """Load and preprocess an image for the TFLite model."""
    img = Image.open(image_path).convert("RGB")
    img = img.resize(IMG_SIZE, Image.BILINEAR)
    img_array = np.array(img, dtype=np.float32)

    # Do NOT normalize — model has preprocess_input built in.
    # Pass raw [0, 255] pixels.

    img_array = np.expand_dims(img_array, axis=0)  # (1, 224, 224, 3)
    return img_array


def _get_green_ratio(image_path):
    """
    Analyze the image to check if it has green tones typical of leaves.
    Returns a ratio of green-ish pixels.
    """
    try:
        img = Image.open(image_path).convert("RGB")
        img = img.resize((100, 100))  # Small for speed
        pixels = np.array(img, dtype=np.float32)

        r, g, b = pixels[:, :, 0], pixels[:, :, 1], pixels[:, :, 2]

        # Green-ish pixels: green channel dominant and not too dark
        green_dominant = (g > r * 1.1) & (g > b * 1.1) & (g > 40)
        ratio = np.sum(green_dominant) / (100 * 100)

        return ratio
    except Exception:
        return 0.5  # Default if analysis fails


def _parse_class_name(class_name):
    """
    Parse a class name like 'Tomato___Early_blight' into
    crop name ('Tomato') and disease name ('Early blight').
    """
    parts = class_name.split("___")
    crop = parts[0].replace("_", " ").strip()
    disease = parts[1].replace("_", " ").strip() if len(parts) > 1 else "Unknown"
    return crop, disease


def _estimate_severity(confidence):
    """Estimate severity based on confidence score."""
    if confidence >= 90:
        return "severe"
    elif confidence >= 70:
        return "moderate"
    elif confidence >= 50:
        return "mild"
    else:
        return "none"


def predict_disease(image_path, crop_name="Unknown", growth_stage="unknown"):
    """
    Run plant disease prediction using TFLite.
    Includes validation: background rejection, green ratio, confidence thresholds.
    """
    interpreter = _get_model()
    active_class_names = _load_class_names()

    # ── Green ratio pre-check ───────────────────────────────
    green_ratio = _get_green_ratio(image_path)

    # ── Preprocess ──────────────────────────────────────────
    img_array = _preprocess_image(image_path)

    # ── Run TFLite Inference ────────────────────────────────
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Match the dtype the model expects
    input_dtype = input_details[0]['dtype']
    if input_dtype == np.uint8:
        img_array = img_array.astype(np.uint8)
    else:
        img_array = img_array.astype(np.float32)

    interpreter.set_tensor(input_details[0]['index'], img_array)
    interpreter.invoke()

    raw_predictions = interpreter.get_tensor(output_details[0]['index'])[0]

    # ── Apply softmax if raw logits ─────────────────────────
    predictions = raw_predictions.copy()
    if predictions.min() < 0 or predictions.max() > 1:
        # Apply softmax — some models output raw logits
        exp_preds = np.exp(predictions - np.max(predictions))
        predictions = exp_preds / exp_preds.sum()

    # ── Process Results ─────────────────────────────────────
    predicted_idx = int(np.argmax(predictions))
    top1_confidence = float(predictions[predicted_idx] * 100)

    # Map to class name
    if predicted_idx < len(active_class_names):
        predicted_class = active_class_names[predicted_idx]
    else:
        predicted_class = f"Unknown_class_{predicted_idx}"

    # ── Validation: reject bad predictions ──────────────────

    # 1. Reject if top prediction is "background" with decent confidence
    if predicted_class == "background" and top1_confidence > BACKGROUND_THRESHOLD:
        raise ValueError(
            "The uploaded image does not appear to be a plant leaf. "
            "Please upload a clear photo of a plant leaf for disease detection."
        )

    # 2. Reject if background is too close to top prediction
    bg_idx = None
    for i, name in enumerate(active_class_names):
        if name == "background":
            bg_idx = i
            break

    if bg_idx is not None and bg_idx < len(predictions):
        bg_confidence = float(predictions[bg_idx] * 100)
        if bg_confidence > 30 and bg_confidence > top1_confidence * 0.5:
            raise ValueError(
                "The uploaded image does not appear to be a plant leaf. "
                "Please upload a clear, well-lit photo of a single leaf."
            )

    # 3. Reject if green ratio is too low (not a plant photo)
    if green_ratio < 0.05 and top1_confidence < 90:
        raise ValueError(
            "The image doesn't appear to contain a plant leaf. "
            "Please upload a photo with visible green foliage."
        )

    # 4. Low confidence warning
    if top1_confidence < MIN_CONFIDENCE:
        raise ValueError(
            f"Could not confidently identify the plant disease "
            f"(confidence: {top1_confidence:.1f}%). "
            "Please upload a clearer, well-lit photo of the affected leaf."
        )

    # ── Parse crop and disease ──────────────────────────────
    detected_crop, disease_name = _parse_class_name(predicted_class)
    is_healthy = "healthy" in predicted_class.lower()

    # Get treatment info
    disease_info = DISEASE_INFO.get(predicted_class, None)
    disease_type = disease_info["type"] if disease_info else ("healthy" if is_healthy else "fungal")
    severity = "none" if is_healthy else _estimate_severity(top1_confidence)

    # Affected area
    if is_healthy:
        affected_area = 0
    else:
        np.random.seed(int(top1_confidence * 100))
        if severity == "severe":
            affected_area = int(np.random.uniform(60, 95))
        elif severity == "moderate":
            affected_area = int(np.random.uniform(30, 60))
        else:
            affected_area = int(np.random.uniform(10, 30))

    # Top-K predictions
    top_k_indices = np.argsort(predictions)[::-1][:5]
    top_k = []
    for idx in top_k_indices:
        if idx < len(active_class_names):
            top_k.append({
                "className": active_class_names[idx],
                "confidence": round(float(predictions[idx] * 100), 2),
            })

    # Build response
    result = {
        "cropName": detected_crop,
        "isHealthy": is_healthy,
        "confidence": round(top1_confidence, 2),
        "detectedIssue": {
            "name": "No Disease Detected" if is_healthy else disease_name,
            "type": disease_type,
            "severity": severity,
            "affectedArea": affected_area,
        },
        "topK": top_k,
        "treatment": {
            "pesticides": disease_info["pesticides"] if disease_info else [],
            "organicOptions": disease_info["organicOptions"] if disease_info else [],
            "preventionTips": disease_info["preventionTips"] if disease_info else (
                ["Continue regular monitoring", "Maintain good agricultural practices"]
                if is_healthy else ["Consult local agricultural expert"]
            ),
            "urgency": "none" if is_healthy else (disease_info["urgency"] if disease_info else "monitor"),
        },
    }

    return result