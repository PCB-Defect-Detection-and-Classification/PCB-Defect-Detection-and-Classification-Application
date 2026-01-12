import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np

# ==========================================
# 1. DIRECTORY SETUP & TRANSFORMS (Module 3)
# ==========================================
DATASET_PATH = "./dataset"
os.makedirs("./models", exist_ok=True)
os.makedirs("./results", exist_ok=True)

# ImageNet normalization is required for EfficientNet to perform correctly
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

class PCBDataset(Dataset):
    def __init__(self, file_list, labels, transform):
        self.file_list = file_list
        self.labels = labels
        self.transform = transform
    def __len__(self): return len(self.file_list)
    def __getitem__(self, idx):
        img_path = os.path.join(DATASET_PATH, self.file_list[idx])
        img = Image.open(img_path).convert('RGB')
        return self.transform(img), self.labels[idx]

# Load and Split Data (80% Train, 20% Test)
all_files = [f for f in os.listdir(DATASET_PATH) if f.endswith('.png')]
labels = [0 if f.startswith('good') else 1 for f in all_files]

# Shuffle for better learning
combined = list(zip(all_files, labels))
np.random.shuffle(combined)
all_files, labels = zip(*combined)

split = int(0.8 * len(all_files))
train_ds = PCBDataset(all_files[:split], labels[:split], transform)
test_ds = PCBDataset(all_files[split:], labels[split:], transform)

train_loader = DataLoader(train_ds, batch_size=16, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=16)

# ==========================================
# 2. EFFICIENTNET-B0 MODEL (Module 3)
# ==========================================
print("Initializing EfficientNet-B0 for 95%+ accuracy...")
model = models.efficientnet_b0(weights='DEFAULT')

# Unfreeze the last few layers to allow fine-tuning on PCB features
for param in model.parameters():
    param.requires_grad = False
for param in model.features[-2:].parameters(): 
    param.requires_grad = True

# Custom classifier for PCB Defect Detection
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Sequential(
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(0.4),
    nn.Linear(256, 2)
)

# Use a slightly lower learning rate for stable convergence to 95%+
optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=0.0005)
criterion = nn.CrossEntropyLoss()

# ==========================================
# 3. TRAINING LOOP (Module 3 Deliverables)
# ==========================================
epochs = 15 # Increased epochs to ensure accuracy target
history = {'loss': [], 'acc': []}

print(f"Starting Training on {len(train_ds)} images...")
for epoch in range(epochs):
    model.train()
    running_loss, correct = 0.0, 0
    for inputs, lbls in train_loader:
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, lbls)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, preds = torch.max(outputs, 1)
        correct += (preds == lbls).sum().item()
    
    epoch_acc = 100 * correct / len(train_ds)
    history['loss'].append(running_loss/len(train_loader))
    history['acc'].append(epoch_acc)
    print(f"Epoch {epoch+1}/{epochs} | Loss: {history['loss'][-1]:.4f} | Acc: {epoch_acc:.2f}%")

# ==========================================
# 4. EVALUATION & VISUALIZATION (Module 4)
# ==========================================
print("\nGenerating Milestone Deliverables...")
model.eval()
y_true, y_pred = [], []

with torch.no_grad():
    for inputs, lbls in test_loader:
        outputs = model(inputs)
        _, preds = torch.max(outputs, 1)
        y_true.extend(lbls.tolist())
        y_pred.extend(preds.tolist())

# Save Accuracy/Loss Plot

plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(history['loss'], label='Loss', color='#e74c3c', linewidth=2)
plt.title('Training Loss (Module 3)')
plt.xlabel('Epochs')
plt.subplot(1, 2, 2)
plt.plot(history['acc'], label='Accuracy', color='#3498db', linewidth=2)
plt.axhline(y=95, color='green', linestyle='--', label='Target 95%')
plt.title('Training Accuracy (Module 3)')
plt.xlabel('Epochs')
plt.savefig("./results/performance_metrics.png")

# Save Confusion Matrix

cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Greens', xticklabels=['Good', 'Defect'], yticklabels=['Good', 'Defect'])
plt.title("Confusion Matrix (Module 4)")
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.savefig("./results/confusion_matrix.png")

# Final Deliverable Saves
torch.save(model.state_dict(), "./models/efficientnet_pcb.pth")
report = classification_report(y_true, y_pred, target_names=['Good', 'Defect'])
with open("./results/evaluation_report.txt", "w") as f:
    f.write("MILESTONE 2: FINAL EVALUATION REPORT\n")
    f.write("="*35 + "\n")
    f.write(report)

print("\n✅ MILESTONE 2 COMPLETE!")
print("- Model saved: ./models/efficientnet_pcb.pth")
print("- Plots saved: ./results/performance_metrics.png")
print("- Matrix saved: ./results/confusion_matrix.png")
print("- Report saved: ./results/evaluation_report.txt")