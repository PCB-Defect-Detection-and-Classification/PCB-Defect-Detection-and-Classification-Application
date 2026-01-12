import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import cv2
import numpy as np

# Module 6: Modularized Inference Function
class PCBInference:
    def __init__(self, model_path):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = self._load_model(model_path)
        self.transform = transforms.Compose([
            transforms.Resize((128, 128)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])

    def _load_model(self, path):
        # Must match Milestone 2 Architecture
        model = models.efficientnet_b0()
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(256, 2)
        )
        model.load_state_dict(torch.load(path, map_location=self.device))
        model.to(self.device)
        model.eval()
        return model

    def predict(self, image):
        # Preprocess
        img_tensor = self.transform(image).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
        
        label = "Defect" if predicted.item() == 1 else "Good"
        score = confidence.item() * 100
        
        # Post-processing: Generate an annotated image
        return self._annotate_image(image, label, score)

    def _annotate_image(self, image, label, score):
        # Convert PIL to OpenCV format
        img_cv = cv2.cvtColor(np.array(image), cv2.COLOR_RGB2BGR)
        h, w, _ = img_cv.shape
        
        color = (0, 0, 255) if label == "Defect" else (0, 255, 0)
        
        # Module 5/6: Draw bounding box (For classification, we box the whole frame)
        cv2.rectangle(img_cv, (10, 10), (w-10, h-10), color, 4)
        
        # Add Label text
        text = f"{label} ({score:.1f}%)"
        cv2.putText(img_cv, text, (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
        
        return cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB), label, score