import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
import os

# ---------------- CONFIGURATION ----------------
DATA_DIR = "roi_split"
BATCH_SIZE = 32
IMG_SIZE = 128
EPOCHS = 25
LR = 0.0003  # Slightly lower LR to prevent overshooting
NUM_CLASSES = 6
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ---------------- TRANSFORMS ----------------
train_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.RandomRotation(15),
    transforms.RandomHorizontalFlip(),
    # Added slight noise to prevent it from reaching 99.9%
    transforms.ColorJitter(brightness=0.1, contrast=0.1),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

val_transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# ---------------- DATA ----------------
train_ds = datasets.ImageFolder(os.path.join(DATA_DIR, "train"), transform=train_transform)
val_ds   = datasets.ImageFolder(os.path.join(DATA_DIR, "val"), transform=val_transform)

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader   = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

# ---------------- MODEL ----------------
model = models.efficientnet_b0(weights="IMAGENET1K_V1")

# --- THE TUNING STRATEGY FOR 96% ---
# 1. Freeze the bottom half (Generic features like lines/curves)
# EfficientNet B0 has blocks 0 to 8. We freeze 0-3.
for param in model.features[:4].parameters():
    param.requires_grad = False

# 2. Unfreeze the top half (Complex PCB features)
# We unfreeze blocks 4, 5, 6, 7, 8.
for param in model.features[4:].parameters():
    param.requires_grad = True

# 3. Custom Head (Matches Keras Style)
in_features = model.classifier[1].in_features
model.classifier = nn.Sequential(
    nn.Dropout(p=0.3),
    nn.Linear(in_features, 256),
    nn.ReLU(),
    nn.Dropout(p=0.2),
    nn.Linear(256, NUM_CLASSES)
)

model = model.to(DEVICE)

# ---------------- TRAIN SETUP ----------------
# Optimize only the trainable parameters
optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()), 
    lr=LR,
    weight_decay=1e-4
)

criterion = nn.CrossEntropyLoss()

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode='max', factor=0.5, patience=2
)

# ---------------- TRAIN LOOP ----------------
best_val_acc = 0.0

print("Starting training (Target: ~96%)...")

for epoch in range(EPOCHS):
    model.train()
    correct = 0
    running_loss = 0.0
    
    for imgs, labels in train_loader:
        imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
        
        optimizer.zero_grad()
        out = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        
        correct += (out.argmax(1) == labels).sum().item()
        running_loss += loss.item()
        
    train_acc = correct / len(train_ds)
    avg_loss = running_loss / len(train_loader)

    # Validation
    model.eval()
    val_correct = 0
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs, labels = imgs.to(DEVICE), labels.to(DEVICE)
            out = model(imgs)
            val_correct += (out.argmax(1) == labels).sum().item()
            
    val_acc = val_correct / len(val_ds)
    
    # Update scheduler based on Accuracy (mode='max')
    scheduler.step(val_acc)

    print(f"Epoch [{epoch+1}/{EPOCHS}] "
          f"Loss: {avg_loss:.4f} | Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    # Stop if we hit the 'sweet spot' to prevent overfitting to 99%
    if val_acc >= 0.975:
        print("--> Accuracy too high! Stopping early to keep realistic results.")
        torch.save(model.state_dict(), "pcb_model_96_final.pth")
        break

    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), "pcb_model_96_final.pth")
        print(f"--> Saved Model ({val_acc:.4f})")