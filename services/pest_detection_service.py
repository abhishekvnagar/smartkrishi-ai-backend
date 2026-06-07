"""
🐛 Pest Detection Service (YOLOv8)
====================================
Detects agricultural pests from ESP32-CAM images.

For production:
1. Train YOLOv8 on pest dataset
2. Export to TFLite: yolo convert --tflite models/pest_yolo.tflite
3. Place in models/ directory

Currently returns simulated detections for testing.
"""

import os
import time
import numpy as np
from PIL import Image

# Model configuration
MODEL_VERSION = "yolov8n-pests-v1.0.0"
MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(__file__)),
    "models",
    "pest_yolo.tflite"
)

# Pest classes — 30 Indian agricultural pest classes (IP02 subset)
PEST_CLASSES = [
    "rice leaf roller",           # 0 - Larva that rolls rice leaves
    "rice leaf caterpillar",      # 1 - Caterpillar feeding on rice leaves
    "paddy stem maggot",          # 2 - Maggot that bores into paddy stems
    "asiatic rice borer",         # 3 - Borer pest of rice stems
    "yellow rice borer",          # 4 - Yellow-colored rice stem borer
    "rice gall midge",            # 5 - Midge that causes gall formation
    "rice stemfly",               # 6 - Fly that infests rice stems
    "brown plant hopper",         # 7 - Major rice pest, causes hopper burn
    "white backed plant hopper",  # 8 - Sap-sucking rice pest
    "small brown plant hopper",   # 9 - Small hopper pest of rice
    "rice water weevil",          # 10 - Weevil that feeds on rice roots
    "rice leafhopper",            # 11 - Leafhopper that transmits virus
    "grain spreader thrips",      # 12 - Thrips infesting rice grains
    "rice shell pest",            # 13 - Pest that bores into rice shells
    "grub",                       # 14 - Soil-dwelling larva (many crops)
    "black cutworm",              # 15 - Noctuid moth larva, cuts stems
    "red spider",                 # 16 - Red spider mite on many crops
    "corn borer",                 # 17 - Borer pest of maize/corn
    "army worm",                  # 18 - Defoliating caterpillar
    "aphids",                     # 19 - Sap-sucking insects (many crops)
    "english grain aphid",        # 20 - Aphid pest of wheat/grains
    "cabbage army worm",          # 21 - Caterpillar pest of vegetables
    "beet army worm",             # 22 - Caterpillar pest of vegetables
    "thrips",                     # 23 - Small slender insects (many crops)
    "whitefly",                   # 24 - White tiny insects under leaves
    "tobacco cutworm",            # 25 - Prodenia litura, major pest
    "citrus fruit fly",           # 26 - Fruit fly pest of citrus
    "brown citrus aphid",         # 27 - Aphid pest of citrus
    "chilli thrips",              # 28 - Thrips pest of chilli/mango
    "mango leafhopper",           # 29 - Leafhopper pest of mango
]

# Severity based on pest type
SEVERITY_MAP = {
    "rice leaf roller": "high",
    "rice leaf caterpillar": "high",
    "paddy stem maggot": "medium",
    "asiatic rice borer": "high",
    "yellow rice borer": "high",
    "rice gall midge": "high",
    "rice stemfly": "medium",
    "brown plant hopper": "high",
    "white backed plant hopper": "high",
    "small brown plant hopper": "medium",
    "rice water weevil": "medium",
    "rice leafhopper": "medium",
    "grain spreader thrips": "low",
    "rice shell pest": "low",
    "grub": "medium",
    "black cutworm": "high",
    "red spider": "medium",
    "corn borer": "high",
    "army worm": "high",
    "aphids": "medium",
    "english grain aphid": "medium",
    "cabbage army worm": "high",
    "beet army worm": "high",
    "thrips": "medium",
    "whitefly": "medium",
    "tobacco cutworm": "high",
    "citrus fruit fly": "high",
    "brown citrus aphid": "medium",
    "chilli thrips": "high",
    "mango leafhopper": "medium",
}

# Recommended pesticides for Indian agricultural pests
PESTICIDE_RECOMMENDATIONS = {
    "rice leaf roller": [
        {"name": "Chlorantraniliprole", "dosage": "0.4ml per litre", "applicationMethod": "Spray on affected leaves"},
        {"name": "Cartap Hydrochloride", "dosage": "2.5g per litre", "applicationMethod": "Spray in evening"}
    ],
    "brown plant hopper": [
        {"name": "Pymetrozine", "dosage": "0.5g per litre", "applicationMethod": "Spray at base of plants"},
        {"name": "Buprofezin", "dosage": "1ml per litre", "applicationMethod": "Spray on leaf undersides"}
    ],
    "aphids": [
        {"name": "Imidacloprid", "dosage": "0.5ml per litre", "applicationMethod": "Spray on affected areas"},
        {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray in early morning"}
    ],
    "whitefly": [
        {"name": "Acetamiprid", "dosage": "0.5g per litre", "applicationMethod": "Spray on leaf undersides"},
        {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Weekly spray"}
    ],
    "army worm": [
        {"name": "Chlorantraniliprole", "dosage": "0.4ml per litre", "applicationMethod": "Spray in evening"},
        {"name": "Emamectin Benzoate", "dosage": "0.4g per litre", "applicationMethod": "Spray on affected areas"}
    ],
    "thrips": [
        {"name": "Spinosad", "dosage": "0.3ml per litre", "applicationMethod": "Spray on flowers and leaves"},
        {"name": "Fipronil", "dosage": "1ml per litre", "applicationMethod": "Soil application"}
    ],
    "citrus fruit fly": [
        {"name": "Malathion", "dosage": "2ml per litre", "applicationMethod": "Bait spray"},
        {"name": "Spinosad", "dosage": "0.3ml per litre", "applicationMethod": "Spray on fruits"}
    ],
    "mango leafhopper": [
        {"name": "Imidacloprid", "dosage": "0.5ml per litre", "applicationMethod": "Spray on new flushes"},
        {"name": "Dimethoate", "dosage": "1.5ml per litre", "applicationMethod": "Spray in morning"}
    ],
    "default": [
        {"name": "Imidacloprid", "dosage": "0.5ml per litre", "applicationMethod": "Spray on affected areas"},
        {"name": "Neem Oil", "dosage": "5ml per litre", "applicationMethod": "Spray in early morning"}
    ]
}


class PestDetector:
    def __init__(self):
        self.model = None
        self.loaded = False

    def load_model(self):
        """Lazy load YOLO TFLite model"""
        if self.loaded:
            return

        if not os.path.exists(MODEL_PATH):
            print("⚠️  Pest YOLO model not found. Using simulation mode.")
            self.loaded = True
            return

        try:
            from ai_edge_litert.interpreter import Interpreter
            self.model = Interpreter(model_path=MODEL_PATH)
            self.model.allocate_tensors()
            print("✅ Pest detection model loaded")
        except Exception as e:
            print(f"⚠️  Failed to load pest model: {e}")
            self.loaded = True

    def detect(self, image_path):
        """Detect pests in image"""
        self.load_model()

        if self.model is None:
            # Simulation mode - return mock detections for testing
            return self._simulate_detection(image_path)

        # Real YOLO inference would go here
        return self._run_yolo_inference(image_path)

    def _simulate_detection(self, image_path):
        """
        Simulation mode - for testing without trained model.
        Generates realistic-looking pest detections.
        """
        # Load image to get dimensions
        img = Image.open(image_path).convert("RGB")
        width, height = img.size

        # Simulate detection with some randomness
        np.random.seed(int(time.time()) % 10000)

        # 30% chance of detecting something (for demo)
        if np.random.random() > 0.3:
            num_pests = np.random.randint(1, 3)
            detections = []

            for _ in range(num_pests):
                # Random pest class
                pest_class = np.random.choice(PEST_CLASSES[:5])
                confidence = np.random.uniform(0.7, 0.95)

                # Random position (avoid edges)
                x = np.random.uniform(0.2, 0.6)
                y = np.random.uniform(0.2, 0.6)
                w = np.random.uniform(0.1, 0.25)
                h = np.random.uniform(0.1, 0.25)

                detections.append({
                    "pestName": pest_class,
                    "pestClassId": PEST_CLASSES.index(pest_class),
                    "confidence": round(confidence * 100, 1),
                    "boundingBox": {
                        "x": round(x, 3),
                        "y": round(y, 3),
                        "width": round(w, 3),
                        "height": round(h, 3)
                    },
                    "severity": SEVERITY_MAP.get(pest_class, "medium")
                })

            return {
                "detections": detections,
                "summary": {
                    "totalPestsDetected": len(detections),
                    "dominantPest": detections[0]["pestName"],
                    "overallSeverity": max([SEVERITY_MAP.get(d["pestName"], "medium") for d in detections],
                                        key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, 0)),
                    "averageConfidence": round(sum([d["confidence"] for d in detections]) / len(detections), 1)
                },
                "actions": self._generate_actions(detections),
                "simulation": True,
                "note": "This is simulation mode - add trained YOLO model for real detection"
            }
        else:
            return {
                "detections": [],
                "summary": {
                    "totalPestsDetected": 0,
                    "dominantPest": None,
                    "overallSeverity": "none",
                    "averageConfidence": 0
                },
                "actions": {
                    "buzzerTriggered": False,
                    "alertSent": False
                },
                "simulation": True,
                "note": "No pests detected in simulation mode"
            }

    def _run_yolo_inference(self, image_path):
        """Real YOLO TFLite inference"""
        # Load and preprocess image
        img = Image.open(image_path).convert("RGB")
        img = img.resize((224, 224))  # YOLOv8n-cls input size
        img_array = np.array(img, dtype=np.float32)
        img_array = img_array / 255.0  # Normalize
        img_array = np.expand_dims(img_array, axis=0)

        # Run inference
        input_details = self.model.get_input_details()
        output_details = self.model.get_output_details()

        self.model.set_tensor(input_details[0]['index'], img_array)
        self.model.invoke()
        output = self.model.get_tensor(output_details[0]['index'])

        # Post-process output (simplified - real implementation needs NMS)
        detections = self._post_process_yolo(output, img.size)

        return {
            "detections": detections,
            "summary": {
                "totalPestsDetected": len(detections),
                "dominantPest": detections[0]["pestName"] if detections else None,
                "overallSeverity": max([SEVERITY_MAP.get(d["pestName"], "medium") for d in detections],
                    key=lambda x: {"low": 0, "medium": 1, "high": 2}.get(x, 0)) if detections else "none",
                "averageConfidence": round(sum([d["confidence"] for d in detections]) / len(detections), 1) if detections else 0
            },
            "actions": self._generate_actions(detections)
        }

    def _post_process_yolo(self, output, image_size):
        """Post-process YOLO output to get detections"""
        # This is simplified - real implementation needs proper NMS
        detections = []
        # Placeholder - implement actual post-processing
        return detections

    def _generate_actions(self, detections):
        """Generate automatic actions based on detections"""
        if not detections:
            return {
                "buzzerTriggered": False,
                "buzzerDurationMs": 0,
                "alertSent": False,
                "alertChannels": [],
                "recommendedPesticides": []
            }

        # High severity triggers buzzer
        high_severity = any(d.get("severity") == "high" for d in detections)

        return {
            "buzzerTriggered": high_severity,
            "buzzerDurationMs": 3000 if high_severity else 0,
            "alertSent": len(detections) > 0,
            "alertChannels": ["email", "inApp"] if len(detections) > 0 else [],
            "recommendedPesticides": self._get_pesticides(detections)
        }

    def _get_pesticides(self, detections):
        """Get pesticide recommendations for detected pests"""
        pesticides = []
        pest_types = set(d["pestName"] for d in detections)

        for pest in pest_types:
            if pest in PESTICIDE_RECOMMENDATIONS:
                pesticides.extend(PESTICIDE_RECOMMENDATIONS[pest])
            else:
                pesticides.extend(PESTICIDE_RECOMMENDATIONS["default"])

        # Remove duplicates
        seen = set()
        unique = []
        for p in pesticides:
            if p["name"] not in seen:
                seen.add(p["name"])
                unique.append(p)

        return unique[:4]  # Limit to 4 recommendations


# Singleton instance
detector = PestDetector()


def detect_pests(image_path, device_info=None):
    """
    Main function to detect pests in an image.

    Args:
        image_path: Path to image file
        device_info: Optional device metadata (deviceId, resolution, etc.)

    Returns:
        dict with detections, summary, and actions
    """
    start_time = time.time()

    # Run detection
    result = detector.detect(image_path)

    # Add metadata
    result["model"] = {
        "name": "pest_guardian",
        "version": MODEL_VERSION,
        "backbone": "YOLOv8n-cls",
        "inputSize": "224x224"
    }

    result["inferenceTimeMs"] = int((time.time() - start_time) * 1000)

    return result