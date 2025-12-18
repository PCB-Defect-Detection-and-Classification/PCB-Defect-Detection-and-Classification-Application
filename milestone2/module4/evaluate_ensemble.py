import torch
import torch.nn as nn
from torchvision import transforms
from torch.utils.data import DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report, accuracy_score
import sys
import os
import torch.nn.functional as F

# Add module3 to path to import dataset and model
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../module3')))
from dataset import PCBDefectDataset
from model import get_model

def evaluate_ensemble():
    # Configuration
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "../../module2_outputs/labeled_samples")
    MODEL_DIR = os.path.join(BASE_DIR, "../models")
    OUTPUT_DIR = os.path.join(BASE_DIR, "../outputs")
    TEST_INDICES_PATH = os.path.join(MODEL_DIR, "test_indices.pth")
    
    # Model 1 Config (ResNet50)
    MODEL1_NAME = "resnet50"
    MODEL1_PATH = os.path.join(MODEL_DIR, "resnet50_pcb.pth")
    IMG_SIZE1 = 300
    
    # Model 2 Config (EfficientNetV2-S)
    MODEL2_NAME = "efficientnet_v2_s"
    MODEL2_PATH = os.path.join(MODEL_DIR, "efficientnet_v2_s_pcb.pth")
    IMG_SIZE2 = 384
    
    BATCH_SIZE = 32
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Transforms (using the same normalization stats we calculated)
    # Mean: [0.1521, 0.3388, 0.1654], Std: [0.0518, 0.0703, 0.0499]
    norm_mean = [0.1521, 0.3388, 0.1654]
    norm_std = [0.0518, 0.0703, 0.0499]

    transform1 = transforms.Compose([
        transforms.Resize((IMG_SIZE1, IMG_SIZE1)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])
    
    transform2 = transforms.Compose([
        transforms.Resize((IMG_SIZE2, IMG_SIZE2)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ])
    
    # We need a custom dataset class or method to return ONE image transformed in TWO ways
    # Or simpler: Just load the dataset twice with different transforms and iterate in lockstep.
    # Since we use saved indices, order is preserved.
    
    print("Loading test data...")
    full_dataset1 = PCBDefectDataset(root_dir=DATA_DIR, transform=transform1)
    full_dataset2 = PCBDefectDataset(root_dir=DATA_DIR, transform=transform2)
    classes = full_dataset1.classes
    num_classes = len(classes)
    
    if os.path.exists(TEST_INDICES_PATH):
        test_indices = torch.load(TEST_INDICES_PATH)
        test_subset1 = torch.utils.data.Subset(full_dataset1, test_indices)
        test_subset2 = torch.utils.data.Subset(full_dataset2, test_indices)
        print(f"Loaded {len(test_subset1)} test images.")
    else:
        print("Error: Test indices not found!")
        return

    loader1 = DataLoader(test_subset1, batch_size=BATCH_SIZE, shuffle=False)
    loader2 = DataLoader(test_subset2, batch_size=BATCH_SIZE, shuffle=False)
    
    # Load Models
    print(f"Loading {MODEL1_NAME}...")
    model1 = get_model(num_classes, model_name=MODEL1_NAME).to(device)
    model1.load_state_dict(torch.load(MODEL1_PATH, map_location=device))
    model1.eval()
    
    print(f"Loading {MODEL2_NAME}...")
    model2 = get_model(num_classes, model_name=MODEL2_NAME).to(device)
    try:
        model2.load_state_dict(torch.load(MODEL2_PATH, map_location=device))
    except FileNotFoundError:
        print(f"Warning: {MODEL2_PATH} not found yet. Is training finished?")
        return
    model2.eval()
    
    all_preds_ensemble = []
    all_labels = []
    
    print("Evaluating Ensemble...")
    with torch.no_grad():
        # Iterate both loaders
        for (img1, lbl1), (img2, lbl2) in zip(loader1, loader2):
            img1, img2 = img1.to(device), img2.to(device)
            lbl1 = lbl1.to(device)
            
            # Checks
            assert torch.all(lbl1 == lbl2.to(device)), "Labels mismatch between loaders!"
            
            # Forward pass
            out1 = model1(img1)
            out2 = model2(img2)
            
            # Softmax to get probabilities
            prob1 = F.softmax(out1, dim=1)
            prob2 = F.softmax(out2, dim=1)
            
            # Average probabilities (Soft Voting)
            # We can give weights if one model is much better, e.g. 0.4*p1 + 0.6*p2
            # For now, simple average
            ensemble_prob = (prob1 + prob2) / 2.0
            
            _, preds = torch.max(ensemble_prob, 1)
            
            all_preds_ensemble.extend(preds.cpu().numpy())
            all_labels.extend(lbl1.cpu().numpy())
            
    # Metrics
    acc = accuracy_score(all_labels, all_preds_ensemble)
    print(f"Ensemble Test Accuracy: {acc:.4f}")
    
    print("\nClassification Report:")
    unique_labels = sorted(list(set(all_labels)))
    target_names = [classes[i] for i in unique_labels]
    
    print(classification_report(all_labels, all_preds_ensemble, labels=unique_labels, target_names=target_names))
    
    # Save Report
    metrics_path = os.path.join(OUTPUT_DIR, 'ensemble_report.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f"Ensemble Test Accuracy: {acc:.4f}\n\n")
        f.write("Models combined:\n")
        f.write(f"1. {MODEL1_NAME} (300x300)\n")
        f.write(f"2. {MODEL2_NAME} (384x384)\n\n")
        
        f.write("Classification Report:\n")
        f.write(classification_report(all_labels, all_preds_ensemble, labels=list(range(num_classes)), target_names=classes, zero_division=0))
        
    print(f"Ensemble report saved to {metrics_path}")

if __name__ == '__main__':
    evaluate_ensemble()
