import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import torch.nn.functional as F

# -------------------------------
# Model Loading
# -------------------------------
damage_model_path = "models/damage_model.pth"
severity_model_path = "models/severity_model.pth"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_model(model_path, num_classes):
    model = models.resnet18(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.to(device)
    model.eval()
    return model

damage_model = load_model(damage_model_path, num_classes=2)   # Damage vs Whole
severity_model = load_model(severity_model_path, num_classes=3)  # Minor, Moderate, Major

# -------------------------------
# Preprocessing
# -------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

# -------------------------------
# Inference Function
# -------------------------------
def run_model_pipeline(image_path):
    image = Image.open(image_path).convert("RGB")
    img_t = transform(image).unsqueeze(0).to(device)

    # 1️⃣ Damage Detection
    with torch.no_grad():
        damage_outputs = damage_model(img_t)
        damage_probs = F.softmax(damage_outputs, dim=1)[0]
        damage_class = torch.argmax(damage_probs).item()
        damage_conf = round(float(damage_probs[damage_class]), 2)

    damage_type = "Damaged" if damage_class == 0 else "Whole"

    # If image is Whole/No Damage, skip severity
    if damage_type == "Whole":
        return "Whole", "None", "₹0", damage_conf, 0.0

    # 2️⃣ Severity Detection
    with torch.no_grad():
        severity_outputs = severity_model(img_t)
        severity_probs = F.softmax(severity_outputs, dim=1)[0]
        severity_class = torch.argmax(severity_probs).item()
        severity_conf = round(float(severity_probs[severity_class]), 2)

    severity_map = {0: "Minor", 1: "Moderate", 2: "Major"}
    severity_label = severity_map.get(severity_class, "Unknown")

    # 3️⃣ Cost Band Logic
    cost_band_map = {"Minor": "₹5k–₹10k",
                     "Moderate": "₹15k–₹25k",
                     "Major": "₹30k+"}
    cost_band = cost_band_map.get(severity_label, "₹N/A")

    return damage_type, severity_label, cost_band, damage_conf, severity_conf

# -------------------------------
# Test Run
# -------------------------------
if __name__ == "__main__":
    img_path = "test_image.jpg"  # Replace with your test image path
    result = run_model_pipeline(img_path)
    print("\n✅ Inference Result:")
    print(f"Damage: {result[0]}")
    print(f"Severity: {result[1]}")
    print(f"Cost Band: {result[2]}")
    print(f"Damage Confidence: {result[3]}")
    print(f"Severity Confidence: {result[4]}")
