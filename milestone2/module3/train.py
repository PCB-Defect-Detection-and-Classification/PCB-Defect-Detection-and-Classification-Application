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

    # Split Dataset
    total_size = len(full_dataset)
    val_size = int(total_size * VAL_SPLIT)
    test_size = int(total_size * TEST_SPLIT)
    train_size = total_size - val_size - test_size

    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset, [train_size, val_size, test_size], 
        generator=torch.Generator().manual_seed(42)
    )

    # Update transforms for validation and test sets (remove augmentation)
    # Note: random_split wraps the dataset, so we can't easily change transform per split 
    # if they share the underlying dataset object with one transform.
    # A common workaround is to use a custom subset class or just accept training transforms on val for simplicity in this MVP,
    # OR reload the dataset twice. Let's reload for cleanliness.
    
    train_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['train'])
    val_dataset_full = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms['val'])
    
    # Re-split using indices to ensure no overlap if we used same seed, but random_split on different objects might differ.
    # Better approach: Split indices first.
    indices = torch.randperm(total_size, generator=torch.Generator().manual_seed(42)).tolist()
    train_indices = indices[:train_size]
    val_indices = indices[train_size:train_size+val_size]
    test_indices = indices[train_size+val_size:]
    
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
    model = get_model(num_classes=num_classes).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

    # Training Loop
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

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

            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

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
