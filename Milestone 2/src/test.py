import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np
import os
os.makedirs("results", exist_ok=True)


# ---------------- CONFIG ----------------
DATA_DIR = "roi_split/test"
MODEL_PATH = "best_roi_model.pth"
IMG_SIZE = 128
BATCH_SIZE = 32
NUM_CLASSES = 6

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- TRANSFORMS ----------------
transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

# ---------------- DATA ----------------
test_ds = datasets.ImageFolder(DATA_DIR, transform=transform)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

class_names = test_ds.classes
print("Classes:", class_names)

# ---------------- MODEL ----------------
from torchvision.models import efficientnet_b0

model = efficientnet_b0(weights=None)
model.classifier[1] = nn.Linear(model.classifier[1].in_features, NUM_CLASSES)
model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()

# ---------------- EVALUATION ----------------
y_true, y_pred = [], []

with torch.no_grad():
    for imgs, labels in test_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        outputs = model(imgs)
        preds = outputs.argmax(1)

        y_true.extend(labels.cpu().numpy())
        y_pred.extend(preds.cpu().numpy())

# Accuracy
accuracy = np.mean(np.array(y_true) == np.array(y_pred))
print(f"\nTest Accuracy: {accuracy*100:.2f}%")

# Classification Report
report = classification_report(y_true, y_pred, target_names=class_names)
print(report)

# Save report
with open("results/classification_report.txt", "w") as f:
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(8,6))
sns.heatmap(cm, annot=True, fmt="d",
            xticklabels=class_names,
            yticklabels=class_names)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.savefig("results/confusion_matrix.png")
plt.show()
