import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from dataset import PCBDefectDataset
from model import get_model
import time
import copy
import matplotlib.pyplot as plt
import json

def train_model():
    # Configuration
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "../../module2_outputs/labeled_samples")
    MODEL_DIR = os.path.join(BASE_DIR, "../models")
    MODEL_SAVE_PATH = os.path.join(MODEL_DIR, "efficientnet_pcb.pth")
    TEST_INDICES_PATH = os.path.join(MODEL_DIR, "test_indices.pth")
    
    BATCH_SIZE = 32
    NUM_EPOCHS = 20
    LEARNING_RATE = 0.001
    IMG_SIZE = 128
    VAL_SPLIT = 0.1
    TEST_SPLIT = 0.1
    OUTPUT_DIR = os.path.join(BASE_DIR, "../outputs")
    MODEL_NAME = os.environ.get("PCB_MODEL", "efficientnet_b0")  # or "resnet18"
    
    # Device configuration
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Data Transforms
    data_transforms = {
        'train': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.1, contrast=0.1),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
        'val': transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Load Dataset
    full_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['train'])
    num_classes = len(full_dataset.classes)
    print(f"Classes found: {full_dataset.classes}")
    print(f"Total images: {len(full_dataset)}")

    # Stratified Split to ensure all classes are represented in test set
    from collections import defaultdict
    import random
    
    # Group indices by class
    class_indices = defaultdict(list)
    for idx in range(len(full_dataset)):
        _, label = full_dataset[idx]
        class_indices[label].append(idx)
    
    print(f"\nClass distribution:")
    for cls_idx, cls_name in enumerate(full_dataset.classes):
        print(f"  {cls_name}: {len(class_indices[cls_idx])} samples")
    
    # Stratified split: ensure at least 1 sample per class in test set (if possible)
    train_indices = []
    val_indices = []
    test_indices = []
    
    random.seed(42)
    for cls_idx, indices_list in class_indices.items():
        random.shuffle(indices_list)
        cls_size = len(indices_list)
        
        # For each class, try to get at least 1 sample in test set if class has >= 3 samples
        if cls_size >= 3:
            cls_test_size = max(1, int(cls_size * TEST_SPLIT))
            cls_val_size = max(1, int(cls_size * VAL_SPLIT))
            cls_train_size = cls_size - cls_test_size - cls_val_size
        else:
            # For very small classes, put 1 in test if possible, rest in train
            cls_test_size = min(1, cls_size // 3) if cls_size >= 3 else 0
            cls_val_size = min(1, (cls_size - cls_test_size) // 2) if cls_size >= 2 else 0
            cls_train_size = cls_size - cls_test_size - cls_val_size
        
        test_indices.extend(indices_list[:cls_test_size])
        val_indices.extend(indices_list[cls_test_size:cls_test_size+cls_val_size])
        train_indices.extend(indices_list[cls_test_size+cls_val_size:])
    
    # Shuffle the final splits
    random.shuffle(train_indices)
    random.shuffle(val_indices)
    random.shuffle(test_indices)
    
    print(f"\nSplit distribution:")
    print(f"  Train: {len(train_indices)} samples")
    print(f"  Val: {len(val_indices)} samples")
    print(f"  Test: {len(test_indices)} samples")
    
    # Check test set class distribution
    test_class_dist = defaultdict(int)
    for idx in test_indices:
        _, label = full_dataset[idx]
        test_class_dist[label] += 1
    print(f"\nTest set class distribution:")
    for cls_idx, cls_name in enumerate(full_dataset.classes):
        print(f"  {cls_name}: {test_class_dist[cls_idx]} samples")
    
    # Create datasets with proper transforms
    train_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['train'])
    val_dataset_full = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['val'])
    
    train_subset = torch.utils.data.Subset(train_dataset, train_indices)
    val_subset = torch.utils.data.Subset(val_dataset_full, val_indices)
    # We will save test set for Module 4, but we can also define it here
    test_subset = torch.utils.data.Subset(val_dataset_full, test_indices)

    dataloaders = {
        'train': DataLoader(train_subset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0),
        'val': DataLoader(val_subset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    }
    dataset_sizes = {'train': len(train_subset), 'val': len(val_subset)}
    print(f"Train size: {dataset_sizes['train']}, Val size: {dataset_sizes['val']}")

    # Model Setup
    model = get_model(num_classes=num_classes, model_name=MODEL_NAME).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    history = {
        'train_loss': [],
        'val_loss': [],
        'train_acc': [],
        'val_acc': []
    }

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

            # log history
            if phase == 'train':
                history['train_loss'].append(epoch_loss)
                history['train_acc'].append(epoch_acc.item())
            else:
                history['val_loss'].append(epoch_loss)
                history['val_acc'].append(epoch_acc.item())

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # Ensure output dir exists
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    # Plot training curves
    plt.figure(figsize=(10,5))
    plt.subplot(1,2,1)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Loss')
    plt.title('Loss')
    plt.legend()

    plt.subplot(1,2,2)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.xlabel('Epoch')
    plt.ylabel('Accuracy')
    plt.title('Accuracy')
    plt.legend()

    curves_path = os.path.join(OUTPUT_DIR, "train_curves.png")
    plt.tight_layout()
    plt.savefig(curves_path, dpi=150)
    plt.close()
    print(f"Training curves saved to {curves_path}")

    # Save history json
    history_path = os.path.join(OUTPUT_DIR, "train_history.json")
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"Training history saved to {history_path}")

    # Save best model
    model.load_state_dict(best_model_wts)
    if not os.path.exists(MODEL_DIR):
        os.makedirs(MODEL_DIR)
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    print(f"Model saved to {MODEL_SAVE_PATH}")

    # Save test indices for Module 4 evaluation
    torch.save(test_indices, TEST_INDICES_PATH)
    print("Test indices saved.")

if __name__ == '__main__':
    train_model()
