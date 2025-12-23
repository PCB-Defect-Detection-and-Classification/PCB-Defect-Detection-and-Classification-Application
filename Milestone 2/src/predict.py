import os
import cv2
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import efficientnet_b0
import numpy as np

# ---------------- CONFIG ----------------
IMG_SIZE = 128
NUM_CLASSES = 6
MODEL_PATH = "best_roi_model.pth"
INPUT_DIR = "inference_images"
OUTPUT_DIR = "predictions"

CLASS_NAMES = [
    "Missing_hole",
    "Mouse_bite",
    "Open_circuit",
    "Short",
    "Spur",
    "Spurious_copper"
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------------- MODEL ----------------
model = efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ---------------- TRANSFORM ----------------
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- INFERENCE ----------------
for img_name in os.listdir(INPUT_DIR):
    img_path = os.path.join(INPUT_DIR, img_name)

    if not img_name.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    img = cv2.imread(img_path)
    if img is None:
        print(f"Skipping unreadable image: {img_name}")
        continue

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_resized = cv2.resize(img_rgb, (IMG_SIZE, IMG_SIZE))

    img_tensor = transform(img_resized).unsqueeze(0).to(DEVICE)

    with torch.no_grad():
        outputs = model(img_tensor)
        probs = torch.softmax(outputs, dim=1)
        pred_class = probs.argmax(1).item()
        confidence = probs[0][pred_class].item() * 100

    label = f"{CLASS_NAMES[pred_class]} ({confidence:.2f}%)"

    # Draw annotation
    annotated = img.copy()
    cv2.putText(
        annotated,
        label,
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 0, 255),
        2
    )

    save_path = os.path.join(OUTPUT_DIR, img_name)
    cv2.imwrite(save_path, annotated)

    print(f"{img_name} → {label}")

print("Inference completed. Annotated images saved.")
