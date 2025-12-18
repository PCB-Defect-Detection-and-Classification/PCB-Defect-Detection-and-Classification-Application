import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import transforms
from dataset import PCBDefectDataset
from model import get_model
import time
import copy
import matplotlib.pyplot as plt
import json
import torch.nn.functional as F
from collections import defaultdict, Counter
import random

# --- Focal Loss Implementation ---
class FocalLoss(nn.Module):
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super(FocalLoss, self).__init__()
        self.gamma = gamma
        self.reduction = reduction
        # alpha can be None, a float, or a tensor of weights
        self.alpha = alpha

    def forward(self, inputs, targets):
        # inputs: [N, C], targets: [N]
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss

        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        else:
            return focal_loss

def train_model():
    # Configuration
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "../../newdata")
    MODEL_DIR = os.path.join(BASE_DIR, "../models")
    MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "efficientnet_b0_pcb.pth")
    TEST_INDICES_PATH = os.path.join(MODEL_DIR, "test_indices.pth")
    
    BATCH_SIZE = 16
    NUM_EPOCHS = 10 # Reduced for faster CPU training
    LEARNING_RATE = 0.001
    IMG_SIZE = 300 # DenseNet standard/custom
    VAL_SPLIT = 0.1
    TEST_SPLIT = 0.1
    OUTPUT_DIR = os.path.join(BASE_DIR, "../outputs")
    MODEL_NAME = "efficientnet_b0"
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            transforms.RandomRotation(15), # Reduced rotation slightly
            # Removed strong jitter to preserve defect details
            transforms.ToTensor(),
            transforms.Normalize([0.1521, 0.3388, 0.1654], [0.0518, 0.0703, 0.0499])
        ]),
        'val': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.1521, 0.3388, 0.1654], [0.0518, 0.0703, 0.0499])
        ]),
    }

    # Load Dataset
    full_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['train'])
    num_classes = len(full_dataset.classes)
    print(f"Classes found: {full_dataset.classes}")
    
    # --- Stratified Split ---
    class_indices = defaultdict(list)
    for idx in range(len(full_dataset)):
        _, label = full_dataset[idx]
        class_indices[label].append(idx)
    
    train_indices = []
    val_indices = []
    test_indices = []
    
    random.seed(42)
    # Ensure consistent split
    for cls_idx, indices_list in class_indices.items():
        random.shuffle(indices_list)
        cls_size = len(indices_list)
        
        if cls_size >= 3:
            cls_test_size = max(1, int(cls_size * TEST_SPLIT))
            cls_val_size = max(1, int(cls_size * VAL_SPLIT))
        else:
            cls_test_size = min(1, cls_size // 3) if cls_size >= 3 else 0
            cls_val_size = min(1, (cls_size - cls_test_size) // 2) if cls_size >= 2 else 0
            
        test_indices.extend(indices_list[:cls_test_size])
        val_indices.extend(indices_list[cls_test_size:cls_test_size+cls_val_size])
        train_indices.extend(indices_list[cls_test_size+cls_val_size:])
    
    # Shuffle splits
    random.shuffle(train_indices)
    random.shuffle(val_indices)
    # Don't shuffle test_indices strictly needed, but good practice
    
    print(f"Train: {len(train_indices)}, Val: {len(val_indices)}, Test: {len(test_indices)}")
    
    # --- Weighted Random Sampler Setup ---
    # 1. Calculate class counts in TRAIN set
    train_class_counts = defaultdict(int)
    for idx in train_indices:
        _, label = full_dataset[idx]
        train_class_counts[label] += 1
        
    print("Train Class Distribution:")
    for cls_idx in range(num_classes):
        print(f"  {full_dataset.classes[cls_idx]}: {train_class_counts[cls_idx]}")
        
    # 2. Calculate weights for each sample in TRAIN set
    # Weight = 1 / class_count
    class_weights_inv = {}
    for cls_idx in range(num_classes):
        cnt = train_class_counts[cls_idx]
        class_weights_inv[cls_idx] = 1.0 / cnt if cnt > 0 else 0.0
        
    sample_weights = []
    for idx in train_indices:
        _, label = full_dataset[idx]
        sample_weights.append(class_weights_inv[label])
        
    sample_weights = torch.DoubleTensor(sample_weights)
    
    # 3. Create Sampler
    # num_samples can be len(train_indices) or larger to oversample
    train_sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(train_indices), replacement=True)

    # Create Datasets and Loaders
    train_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['train'])
    val_dataset_full = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['val'])
    
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset_full, val_indices)
    
    # loader using sampler (shuffle must be False)
    train_loader = DataLoader(train_subset, batch_size=BATCH_SIZE, sampler=train_sampler, num_workers=0)
    val_loader = DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    dataloaders = {'train': train_loader, 'val': val_loader}
    dataset_sizes = {'train': len(train_subset), 'val': len(val_subset)}

    # Model Setup
    model = get_model(num_classes=num_classes, model_name=MODEL_NAME).to(device)
    
    # Loss: Focal Loss
    # We can pass class weights to Focal Loss too, but Sampler handles the heavy lifting.
    # Let's pass mild weights to handle "hard" examples better.
    # Inverse weights again? Or just uniform? 
    # Since Sampler balances the *batches*, the model sees balanced data. 
    # So we don't strictly need weights in Loss. Let's use Focal Loss purely for "Hard Mining" (gamma).
    criterion = FocalLoss(gamma=2.0) 
    
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) 
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=5)

    # Training Loop
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    history = {'train_loss': [], 'val_loss': [], 'train_acc': [], 'val_acc': []}

    for epoch in range(NUM_EPOCHS):
        print(f'Epoch {epoch}/{NUM_EPOCHS - 1}')
        print('-' * 10)

        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            running_corrects = 0

            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                optimizer.zero_grad()

                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

            if phase == 'val' and epoch_acc >= best_acc: # Save even if equal (latest)
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())
                torch.save(model.state_dict(), MODEL_SAVE_PATH)
                print(f"  Checkpoint. Best acc: {best_acc:.4f}")

        print()
        if phase == 'val':
             scheduler.step(epoch_acc)

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # Output Dir
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Save History & Plots
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='Train')
    plt.plot(history['val_loss'], label='Val')
    plt.title('Loss (Focal)')
    plt.legend()
    plt.subplot(1,2,2)
    plt.plot(history['train_acc'], label='Train')
    plt.plot(history['val_acc'], label='Val')
    plt.title('Accuracy')
    plt.legend()
    plt.savefig(os.path.join(OUTPUT_DIR, "train_curves_focal.png"))
    plt.close()

    model.load_state_dict(best_model_wts)
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    torch.save(test_indices, TEST_INDICES_PATH)
    print("Model and Test Indices Saved.")

if __name__ == '__main__':
    train_model()
