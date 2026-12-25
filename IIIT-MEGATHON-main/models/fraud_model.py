import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18
from collections import OrderedDict

# -----------------------------
# Device Configuration
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# -----------------------------
# Tamper Detection Model
# -----------------------------
MODEL_PATH = "models/tamper_model.pth"


class TamperCNN(nn.Module):
    def __init__(self, num_classes=2):
        super(TamperCNN, self).__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Linear(self.backbone.fc.in_features, num_classes)

    def forward(self, x):
        return self.backbone(x)


# -----------------------------
# Load Model (Safe Loader)
# -----------------------------
def load_tamper_model(checkpoint_path):
    """Safely loads model weights, fixing prefix mismatches if needed."""
    model = TamperCNN().to(device)
    try:
        state_dict = torch.load(checkpoint_path, map_location=device)

        if any(k.startswith("backbone.") for k in state_dict.keys()):
            print("⚙ Detected 'backbone.' prefix — cleaning state_dict for compatibility.")
            new_state_dict = OrderedDict(
                (k.replace("backbone.", ""), v) for k, v in state_dict.items()
            )
            state_dict = new_state_dict

        incompatible = model.load_state_dict(state_dict, strict=False)
        print(f"✅ TamperCNN loaded ({len(incompatible.missing_keys)} missing, "
              f"{len(incompatible.unexpected_keys)} unexpected keys ignored).")

    except Exception as e:
        print(f"❌ Failed to load tamper model: {e}")
        model = TamperCNN().to(device)

    model.eval()
    return model


tamper_model = load_tamper_model(MODEL_PATH)

# -----------------------------
# Image Transform
# -----------------------------
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# -----------------------------
# Fraud Detection Function
# -----------------------------
def run_fraud_model(damage_conf=0.0, severity_conf=0.0, tamper_conf_input=None, image_path=None):
    """
    Returns fraud_label ('Low', 'Medium', 'High') and fraud_confidence (0–1).
    Smarter logic: combines tamper, damage, and severity contexts.
    """

    # Case 1: Direct tamper confidence already available
    if tamper_conf_input is not None:
        fraud_conf = float(tamper_conf_input)
    else:
        if image_path is None:
            raise ValueError("Image path required when tamper_conf_input is None.")

        image = Image.open(image_path).convert("RGB")
        input_tensor = transform(image).unsqueeze(0).to(device)

        with torch.no_grad():
            outputs = tamper_model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            tamper_conf = probs[0, 1].item()  # Probability of Tampered class
            fraud_conf = tamper_conf

    # -----------------------------
    # Context-Aware Fraud Boost
    # -----------------------------
    # If damage is detected confidently but severity is low,
    # there's higher chance the image is AI-generated (fraudulent exaggeration).
    context_boost = 0.0
    if damage_conf > 0.7 and severity_conf < 0.4:
        context_boost = 0.15
    elif damage_conf > 0.6 and severity_conf < 0.5:
        context_boost = 0.10

    fraud_conf = min(fraud_conf + context_boost, 1.0)

    # -----------------------------
    # Label Mapping (more sensitive)
    # -----------------------------
    if fraud_conf >= 0.7:
        fraud_label = "High"
    elif fraud_conf >= 0.5:
        fraud_label = "Medium"
    else:
        fraud_label = "Low"

    return fraud_label, round(fraud_conf, 3)


# -----------------------------
# Standalone Test
# -----------------------------
if __name__ == "__main__":
    test_image = "temp.jpg"
    label, conf = run_fraud_model(image_path=test_image)
    print(f"Fraud Label: {label} | Confidence: {conf*100:.2f}%")
