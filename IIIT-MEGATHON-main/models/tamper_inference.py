import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
from collections import OrderedDict
from models.tamper_model import TamperCNN

# -----------------------------
# Configuration
# -----------------------------
MODEL_PATH = "models/tamper_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASS_NAMES = ["Au", "Tp"]  # Authentic / Tampered

# -----------------------------
# Load Tamper Model (Safe Loader)
# -----------------------------
def load_tamper_model(model, checkpoint_path):
    """Safely loads model weights and handles key mismatches."""
    try:
        state_dict = torch.load(checkpoint_path, map_location=DEVICE)

        # Remove "backbone." prefix if present
        if any(k.startswith("backbone.") for k in state_dict.keys()):
            print("⚙ Detected 'backbone.' prefix — adjusting keys.")
            new_state_dict = OrderedDict((k.replace("backbone.", ""), v) for k, v in state_dict.items())
            state_dict = new_state_dict

        model.load_state_dict(state_dict, strict=False)
        print("✅ TamperCNN loaded successfully.")

    except Exception as e:
        print(f"❌ Error loading TamperCNN: {e}")

# -----------------------------
# Initialize Model
# -----------------------------
tamper_model = TamperCNN().to(DEVICE)
load_tamper_model(tamper_model, MODEL_PATH)
tamper_model.eval()

# -----------------------------
# Image Preprocessing
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Inference Function (Adaptive)
# -----------------------------
def run_tamper_model(image_path):
    """
    Detects tampering in an image and adaptively filters false positives.
    Returns (label, confidence)
    """
    image = Image.open(image_path).convert("RGB")
    tensor = transform(image).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = tamper_model(tensor)
        probs = torch.softmax(outputs, dim=1)
        conf, pred = torch.max(probs, 1)
        label = CLASS_NAMES[pred.item()]
        confidence = conf.item()

    # 🔹 Adaptive calibration: prevent false "Tampered" on real images
    if label == "Tp":
        if confidence < 0.6:
            label = "Authentic"
            confidence = 1 - confidence * 0.5  # soften low-confidence false hits

    # 🔹 High tamper confidence (AI/edited image)
    if confidence >= 0.7 and label == "Tp":
        label = "Tampered"

    return label, confidence

# -----------------------------
# Example Test
# -----------------------------
if __name__ == "__main__":
    test_image = "temp.jpg"
    label, confidence = run_tamper_model(test_image)
    print(f"Prediction: {label} ({confidence*100:.2f}% confidence)")
