import imagehash
from PIL import Image
import numpy as np
from io import BytesIO

# 1️⃣ Image hashing
def get_image_hash(image_path):
    return imagehash.average_hash(Image.open(image_path))

def compare_hashes(hash1, hash2, threshold=5):
    return abs(hash1 - hash2) < threshold

# 2️⃣ Error-Level Analysis
def error_level_analysis(image_path, quality=90):
    image = Image.open(image_path).convert("RGB")
    temp_io = BytesIO()
    image.save(temp_io, 'JPEG', quality=quality)
    temp_io.seek(0)
    recompressed = Image.open(temp_io)
    diff = np.abs(np.array(image, dtype=int) - np.array(recompressed, dtype=int))
    return float(np.mean(diff))

# 3️⃣ Fraud score aggregation
def fraud_score(hash_diff, ela_value, ai_score=0.0):
    score = 0
    if hash_diff > 5: score += 0.3
    if ela_value > 15: score += 0.4
    score += ai_score * 0.3
    return round(min(score, 1.0), 2)
