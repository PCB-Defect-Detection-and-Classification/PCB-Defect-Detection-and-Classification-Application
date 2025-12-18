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
from PIL import Image

# Add module3 to path to import dataset and model
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../module3')))
from dataset import PCBDefectDataset
from model import get_model

def get_tta_transforms(base_size, norm_mean, norm_std):
    """
    Returns a list of TTA transforms.
    Each transform is a complete pipeline from PIL Image to Tensor.
    """
    tta_list = []
    
    # 1. Original
    tta_list.append(transforms.Compose([
        transforms.Resize((base_size, base_size)),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ]))
    
    # 2. Horizontal Flip
    tta_list.append(transforms.Compose([
        transforms.Resize((base_size, base_size)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ]))
    
    # 3. Vertical Flip
    tta_list.append(transforms.Compose([
        transforms.Resize((base_size, base_size)),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ]))
    
    # 4. Both Flips
    tta_list.append(transforms.Compose([
        transforms.Resize((base_size, base_size)),
        transforms.RandomHorizontalFlip(p=1.0),
        transforms.RandomVerticalFlip(p=1.0),
        transforms.ToTensor(),
        transforms.Normalize(norm_mean, norm_std)
    ]))
    
    # 5-8. Rotations (90, 180, 270 degrees)
    for angle in [90, 180, 270]:
        tta_list.append(transforms.Compose([
            transforms.Resize((base_size, base_size)),
            transforms.RandomRotation((angle, angle)),
            transforms.ToTensor(),
            transforms.Normalize(norm_mean, norm_std)
        ]))
    
    return tta_list

def evaluate_ensemble_with_tta():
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

    # Model 3 Config (DenseNet-121)
    MODEL3_NAME = "densenet121"
    MODEL3_PATH = os.path.join(MODEL_DIR, "densenet121_pcb.pth")
    IMG_SIZE3 = 300
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Normalization stats
    norm_mean = [0.1521, 0.3388, 0.1654]
    norm_std = [0.0518, 0.0703, 0.0499]

    # Get TTA transforms for all models
    print("Setting up Test-Time Augmentation (TTA)...")
    tta_transforms1 = get_tta_transforms(IMG_SIZE1, norm_mean, norm_std)
    tta_transforms2 = get_tta_transforms(IMG_SIZE2, norm_mean, norm_std)
    tta_transforms3 = get_tta_transforms(IMG_SIZE3, norm_mean, norm_std)
    print(f"Using {len(tta_transforms1)} augmentations per image")
    
    # Load dataset without transformation (we'll apply TTA manually)
    full_dataset_raw = PCBDefectDataset(root_dir=DATA_DIR, transform=None)
    classes = full_dataset_raw.classes
    num_classes = len(classes)
    
    if os.path.exists(TEST_INDICES_PATH):
        test_indices = torch.load(TEST_INDICES_PATH)
        print(f"Loaded {len(test_indices)} test images.")
    else:
        print("Error: Test indices not found!")
        return

    # Load Models
    print(f"Loading {MODEL1_NAME}...")
    model1 = get_model(num_classes, model_name=MODEL1_NAME).to(device)
    model1.load_state_dict(torch.load(MODEL1_PATH, map_location=device))
    model1.eval()
    
    print(f"Loading {MODEL2_NAME}...")
    model2 = get_model(num_classes, model_name=MODEL2_NAME).to(device)
    model2.load_state_dict(torch.load(MODEL2_PATH, map_location=device))
    model2.eval()

    print(f"Loading {MODEL3_NAME}...")
    model3 = get_model(num_classes, model_name=MODEL3_NAME).to(device)
    model3.load_state_dict(torch.load(MODEL3_PATH, map_location=device))
    model3.eval()
    
    all_preds_ensemble = []
    all_labels = []
    
    print("Evaluating Triple Ensemble with TTA...")
    with torch.no_grad():
        for idx in test_indices:
            # Get raw PIL image and label
            img_path = full_dataset_raw.images[idx]
            label = full_dataset_raw.labels[idx]
            pil_img = Image.open(img_path).convert("RGB")
            
            # Accumulate probabilities across all TTA augmentations
            ensemble_probs = None
            
            for tta_idx in range(len(tta_transforms1)):
                # Apply TTA transform for model 1
                img1 = tta_transforms1[tta_idx](pil_img).unsqueeze(0).to(device)
                out1 = model1(img1)
                prob1 = F.softmax(out1, dim=1)
                
                # Apply TTA transform for model 2
                img2 = tta_transforms2[tta_idx](pil_img).unsqueeze(0).to(device)
                out2 = model2(img2)
                prob2 = F.softmax(out2, dim=1)

                # Apply TTA transform for model 3
                img3 = tta_transforms3[tta_idx](pil_img).unsqueeze(0).to(device)
                out3 = model3(img3)
                prob3 = F.softmax(out3, dim=1)
                
                # Average the three models
                avg_prob = (prob1 + prob2 + prob3) / 3.0
                
                # Accumulate
                if ensemble_probs is None:
                    ensemble_probs = avg_prob
                else:
                    ensemble_probs += avg_prob
            
            # Average across all TTA augmentations
            ensemble_probs = ensemble_probs / len(tta_transforms1)
            
            # Get final prediction
            _, pred = torch.max(ensemble_probs, 1)
            all_preds_ensemble.append(pred.item())
            all_labels.append(label)
            
            # Progress indicator
            if (len(all_preds_ensemble)) % 10 == 0:
                print(f"Processed {len(all_preds_ensemble)}/{len(test_indices)} images...")
    
    # Metrics
    acc = accuracy_score(all_labels, all_preds_ensemble)
    print(f"\n{'='*50}")
    print(f"Triple Ensemble + TTA Test Accuracy: {acc:.4f} ({acc*100:.2f}%)")
    print(f"{'='*50}\n")
    
    print("Classification Report:")
    unique_labels = sorted(list(set(all_labels)))
    target_names = [classes[i] for i in unique_labels]
    
    print(classification_report(all_labels, all_preds_ensemble, labels=unique_labels, target_names=target_names))
    
    # Confusion Matrix
    cm = confusion_matrix(all_labels, all_preds_ensemble, labels=list(range(num_classes)))
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=classes, yticklabels=classes)
    plt.xlabel('Predicted')
    plt.ylabel('True')
    plt.title('Confusion Matrix (Triple Ensemble + TTA)')
    
    if not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        
    plt.savefig(os.path.join(OUTPUT_DIR, 'confusion_matrix_triple_tta.png'))
    print(f"Confusion matrix saved to {os.path.join(OUTPUT_DIR, 'confusion_matrix_triple_tta.png')}")
    
    # Save Report
    metrics_path = os.path.join(OUTPUT_DIR, 'triple_ensemble_tta_report.txt')
    with open(metrics_path, 'w', encoding='utf-8') as f:
        f.write(f"Triple Ensemble + TTA Test Accuracy: {acc:.4f} ({acc*100:.2f}%)\n\n")
        f.write("Models combined:\n")
        f.write(f"1. {MODEL1_NAME} (300x300)\n")
        f.write(f"2. {MODEL2_NAME} (384x384)\n")
        f.write(f"3. {MODEL3_NAME} (300x300)\n\n")
        f.write(f"TTA Augmentations: {len(tta_transforms1)} per image\n")
        f.write("- Original\n")
        f.write("- Horizontal Flip\n")
        f.write("- Vertical Flip\n")
        f.write("- Both Flips\n")
        f.write("- Rotation 90°\n")
        f.write("- Rotation 180°\n")
        f.write("- Rotation 270°\n\n")
        
        f.write("Classification Report:\n")
        f.write(classification_report(all_labels, all_preds_ensemble, labels=list(range(num_classes)), target_names=classes, zero_division=0))
        f.write("\nConfusion Matrix:\n")
        f.write(str(cm))
        
    print(f"Triple Ensemble + TTA report saved to {metrics_path}")

if __name__ == '__main__':
    evaluate_ensemble_with_tta()
