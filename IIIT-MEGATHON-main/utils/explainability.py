"""
Explainability Utility — Real Grad-CAM for ClaimEye
Now with adjustable overlay intensity for Streamlit UI.
"""

import torch
from torchvision import models, transforms
from PIL import Image
import numpy as np
import cv2


def generate_heatmap_overlay(image_path, blend_factor=0.4):
    """
    Generate Grad-CAM visualization for the trained damage detection model.
    blend_factor controls overlay intensity (0.0 - 1.0)
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    model.fc = torch.nn.Linear(num_ftrs, 2)
    model.load_state_dict(torch.load("models/damage_model.pth", map_location=device))
    model.to(device)
    model.eval()

    # Choose last convolutional block
    target_layer = model.layer4[-1]

    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(device)

    # Storage for activations and gradients
    activations, gradients = [], []

    # Forward + backward hooks
    def forward_hook(module, input, output):
        activations.append(output.detach())  # ✅ detach to prevent gradient tracking

    def backward_hook(module, grad_input, grad_output):
        gradients.append(grad_output[0].detach())  # ✅ detach here too

    fh = target_layer.register_forward_hook(forward_hook)
    bh = target_layer.register_full_backward_hook(backward_hook)

    # Forward pass
    output = model(input_tensor)
    pred_class = output.argmax(dim=1).item()

    # Backward pass for target class
    score = output[0, pred_class]
    model.zero_grad()
    score.backward()

    # Convert to NumPy safely
    grad = gradients[0].cpu().numpy()[0]
    act = activations[0].cpu().numpy()[0]

    # Compute channel weights
    weights = np.mean(grad, axis=(1, 2))
    cam = np.zeros(act.shape[1:], dtype=np.float32)

    for i, w in enumerate(weights):
        cam += w * act[i, :, :]

    cam = np.maximum(cam, 0)
    cam = cv2.resize(cam, (224, 224))

    # Normalize for visibility
    cam = cam - np.min(cam)
    cam = cam / (np.max(cam) + 1e-8)
    cam = np.uint8(255 * cam)

    # Apply heatmap and blend
    heatmap = cv2.applyColorMap(cam, cv2.COLORMAP_JET)
    img_np = np.array(image.resize((224, 224)))
    overlay = cv2.addWeighted(img_np, 1 - blend_factor, heatmap, blend_factor, 0)

    overlay_img = Image.fromarray(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))

    # Clean up hooks
    fh.remove()
    bh.remove()

    return overlay_img