import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import sys
import os

# Add module3 to path to import dataset and model
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../module3')))
from dataset import PCBDefectDataset
from model import get_model

def evaluate_model():
    # Configuration
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "../../newdata")
    MODEL_DIR = os.path.join(BASE_DIR, "../models")
    MODEL_PATH = os.path.join(MODEL_DIR, "efficientnet_b0_pcb.pth")
    TEST_INDICES_PATH = os.path.join(MODEL_DIR, "test_indices.pth")
    OUTPUT_DIR = os.path.join(BASE_DIR, "../outputs")
    
    IMG_SIZE = 300
    BATCH_SIZE = 32
    MODEL_NAME = os.environ.get("PCB_MODEL", "efficientnet_b0")  # or "resnet18"
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load Data
    data_transforms = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize([0.1521, 0.3388, 0.1654], [0.0518, 0.0703, 0.0499])
    ])
    
    full_dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=data_transforms)
    classes = full_dataset.classes
    num_classes = len(classes)
    print(f"Classes found in eval: {classes}")
    print(f"Num classes: {num_classes}")
    
    # Load Test Indices
    if os.path.exists(TEST_INDICES_PATH):
        test_indices = torch.load(TEST_INDICES_PATH)
        test_subset = torch.utils.data.Subset(full_dataset, test_indices)
        print(f"Loaded {len(test_subset)} test images from saved indices.")
    else:
        print("Test indices not found. Using random split (warning: might overlap with training data if not careful).")
        # Fallback: just use a portion of the data
        total_size = len(full_dataset)
        test_size = int(total_size * 0.1)
        _, test_subset = torch.utils.data.random_split(full_dataset, [total_size - test_size, test_size])
    
    test_loader = DataLoader(test_subset, batch_size=BATCH_SIZE, shuffle=False)

    # Load Model
    model = get_model(num_classes=num_classes, model_name=MODEL_NAME).to(device)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
    model.eval()

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in test_loader:
            inputs = inputs.to(device)
            labels = labels.to(device)
            
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # Metrics
    acc = accuracy_score(all_labels, all_preds)
    print(f"Test Accuracy: {acc:.4f}")
    
    # Check class distribution in test set
    from collections import Counter
    label_counts = Counter(all_labels)
    print(f"\nTest set class distribution:")
    for cls_idx, cls_name in enumerate(classes):
        count = label_counts.get(cls_idx, 0)
        print(f"  {cls_name}: {count} samples")
    
    print("\nClassification Report:")
    # Get unique labels in test set
    unique_labels = sorted(list(set(all_labels)))
    target_names = [classes[i] for i in unique_labels]
    
    if len(unique_labels) < num_classes:
        print(f"⚠️  Warning: Only {len(unique_labels)} out of {num_classes} classes present in test set.")
        print(f"   Missing classes: {[classes[i] for i in range(num_classes) if i not in unique_labels]}")
        print(f"   Classes with 0.00 metrics have no samples in the test set.\n")
    
    print(classification_report(all_labels, all_preds, labels=unique_labels, target_names=target_names))

    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds, labels=list(range(num_classes)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix')
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix.png'))
    print(f"Confusion matrix saved to {os.path.join(OUTPUT_DIR, 'confusion_matrix.png')}")

    # Save metrics
    metrics_path = os.path.join(OUTPUT_DIR, 'evaluation_report.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f"Test Accuracy: {acc:.4f}\n\n")
        f.write("Test set class distribution:\n")
        for cls_idx, cls_name in enumerate(classes):
            count = label_counts.get(cls_idx, 0)
            f.write(f"  {cls_name}: {count} samples\n")
        f.write("\n")
        
        if len(unique_labels) < num_classes:
            f.write(f"WARNING: Only {len(unique_labels)} out of {num_classes} classes present in test set.\n")
            f.write(f"   Missing classes: {[classes[i] for i in range(num_classes) if i not in unique_labels]}\n")
            f.write(f"   Classes with 0.00 metrics have no samples in the test set.\n\n")
        
        f.write("Classification Report:\n")
        f.write(classification_report(all_labels, all_preds, labels=list(range(num_classes)), target_names=classes, zero_division=0))
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
    print(f"Evaluation report saved to {metrics_path}")

if __name__ == '__main__':
    evaluate_model()
