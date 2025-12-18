import os
import torch
from torchvision import transforms
from torch.utils.data import DataLoader
from dataset import PCBDefectDataset
import sys

# Append module3 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '../module3'))
from dataset import PCBDefectDataset

def calculate_stats():
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    DATA_DIR = os.path.join(BASE_DIR, "../../module2_outputs/labeled_samples")
    
    # Just to tensor, no normalization yet
    transform = transforms.Compose([
        transforms.Resize((384, 384)),
        transforms.ToTensor()
    ])
    
    dataset = PCBDefectDataset(root_dir=DATA_DIR, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=0)
    
    mean = 0.
    std = 0.
    nb_samples = 0.
    
    print(f"Calculating mean and std for {len(dataset)} images...")
    
    for data, _ in loader:
        batch_samples = data.size(0)
        data = data.view(batch_samples, data.size(1), -1)
        mean += data.mean(2).sum(0)
        std += data.std(2).sum(0)
        nb_samples += batch_samples

    mean /= nb_samples
    std /= nb_samples
    
    print(f"Mean: {mean}")
    print(f"Std: {std}")
    
    return mean, std

if __name__ == '__main__':
    calculate_stats()
