import cv2
from PIL import Image, ExifTags
import numpy as np

def preprocess_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError("Could not read image at path: " + image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img, (224, 224))
    img_norm = img_resized / 255.0
    return img_norm

def extract_metadata(image_path):
    try:
        image = Image.open(image_path)
        exif_data = image._getexif()
        if not exif_data:
            return {}
        exif = {ExifTags.TAGS.get(k, k): v for k, v in exif_data.items()}
        return exif
    except Exception:
        return {}
