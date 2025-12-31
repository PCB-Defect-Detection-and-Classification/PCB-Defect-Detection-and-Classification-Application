import torch
import torch.nn as nn
from torchvision import models

def load_model(model_path, num_classes):
    # Load base EfficientNet
    model = models.efficientnet_b0(weights=None)

    # EXACT classifier used in training (Milestone 2)
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.3),
        nn.Linear(1280, 256),
        nn.ReLU(),
        nn.Dropout(p=0.2),
        nn.Linear(256, num_classes)
    )

    # Load trained weights
    state_dict = torch.load(model_path, map_location="cpu")
    model.load_state_dict(state_dict)

    model.eval()
    return model
