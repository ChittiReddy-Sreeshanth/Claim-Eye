import numpy as np
from PIL import Image

def compute_ela_score(img_path, quality=90):
    """
    Computes mean Error Level Analysis (ELA) score for an image.
    """
    image = Image.open(img_path).convert("RGB")
    temp_io = "ela_temp.jpg"
    image.save(temp_io, "JPEG", quality=quality)
    compressed = Image.open(temp_io)
    ela = np.abs(np.array(image, dtype=int) - np.array(compressed, dtype=int))
    return np.mean(ela) / 255.0  # normalized 0-1

def run_fraud_model(damage_conf, severity_conf, tamper_conf, img_path=None):
    """
    Heuristic fraud detection (no ML training)
    Returns fraud label and score.
    """
    # Compute ELA if image provided
    ela_val = compute_ela_score(img_path) if img_path else 0.0

    # Heuristic scoring
    score = 0.0
    score += tamper_conf * 0.5
    score += min(ela_val * 10, 0.5)  # scale 0-0.5

    # Damage vs severity inconsistency
    if damage_conf < 0.3 and severity_conf > 0.7:
        score += 0.2
    if damage_conf > 0.7 and severity_conf < 0.3:
        score += 0.2

    # Clamp score
    score = min(score, 1.0)

    # Fraud label
    if score < 0.3:
        label = "Low"
    elif score < 0.7:
        label = "Medium"
    else:
        label = "High"

    return label, score
