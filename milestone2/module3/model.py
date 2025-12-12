import torch.nn as nn
from torchvision import models

def get_model(num_classes, pretrained=True):
    """
    Returns an EfficientNet-B0 model modified for the specified number of classes.
    """
    # Load EfficientNet B0
    # weights='DEFAULT' is equivalent to pretrained=True in newer torchvision versions
    weights = 'DEFAULT' if pretrained else None
    model = models.efficientnet_b0(weights=weights)
    
    # Modify the classifier head
    # EfficientNet's classifier is a Sequential block, the last layer is a Linear layer
    # We need to replace the last Linear layer to match our number of classes
    
    # Get the input features of the last linear layer
    # The structure is model.classifier[1] for efficientnet_b0
    in_features = model.classifier[1].in_features
    
    # Replace the classifier
    model.classifier[1] = nn.Linear(in_features, num_classes)
    
    return model
