import os
import cv2
import numpy as np
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image
import io
import base64

# --- Model Definition (EfficientNet-B0) ---
def get_model(num_classes):
    model = models.efficientnet_b0(weights=None)
    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model

class InferencePipeline:
    def __init__(self, model_path, classes=None):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.classes = classes or ['missing_hole', 'mouse_bite', 'open_circuit', 'short', 'spur', 'spurious_copper']
        self.num_classes = len(self.classes)
        
        # Load Model
        self.model = get_model(self.num_classes)
        if os.path.exists(model_path):
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
        
        # Image Transform
        self.transform = transforms.Compose([
            transforms.Resize((300, 300)),
            transforms.ToTensor(),
            transforms.Normalize([0.1521, 0.3388, 0.1654], [0.0518, 0.0703, 0.0499])
        ])

    def align_images(self, template, test):
        """Align test image to template using ORB."""
        template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
        
        orb = cv2.ORB_create(nfeatures=2000)
        kp1, des1 = orb.detectAndCompute(template_gray, None)
        kp2, des2 = orb.detectAndCompute(test_gray, None)
        
        if des1 is None or des2 is None:
            return test, None
            
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)[:50]
        
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)
        
        M, mask = cv2.findHomography(dst_pts, src_pts, cv2.RANSAC, 5.0)
        if M is None:
            return test, None
            
        h, w = template.shape[:2]
        aligned = cv2.warpPerspective(test, M, (w, h))
        return aligned, M

    def get_defect_regions(self, template, test):
        """Standard subtraction -> threshold -> contours pipeline."""
        t_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        a_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
        
        diff = cv2.absdiff(t_gray, a_gray)
        _, thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
        filtered = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
        filtered = cv2.dilate(filtered, kernel, iterations=1)
        
        contours, _ = cv2.findContours(filtered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        regions = []
        for cnt in contours:
            if cv2.contourArea(cnt) > 30:
                x, y, w, h = cv2.boundingRect(cnt)
                # Add padding
                pad = 10
                x_p = max(0, x - pad)
                y_p = max(0, y - pad)
                w_p = min(template.shape[1] - x_p, w + 2*pad)
                h_p = min(template.shape[0] - y_p, h + 2*pad)
                regions.append((x_p, y_p, w_p, h_p))
        return regions

    def predict_region(self, roi):
        """Predict class for an ROI image."""
        roi_rgb = cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
        pil_img = Image.fromarray(roi_rgb)
        input_tensor = self.transform(pil_img).unsqueeze(0).to(self.device)
        
        with torch.no_grad():
            outputs = self.model(input_tensor)
            probs = torch.softmax(outputs, dim=1)
            conf, pred = torch.max(probs, 1)
            
        return self.classes[pred.item()], conf.item()

    def process_test_image(self, template_img, test_img):
        """Full pipeline execution."""
        # 1. Align
        aligned, _ = self.align_images(template_img, test_img)
        
        # 2. Find Defect Contours
        bboxes = self.get_defect_regions(template_img, aligned)
        
        # 3. Classify each ROI
        results = []
        annotated = aligned.copy()
        
        for bbox in bboxes:
            x, y, w, h = bbox
            roi = aligned[y:y+h, x:x+w]
            
            label, confidence = self.predict_region(roi)
            results.append({
                'label': label,
                'confidence': confidence,
                'bbox': [int(x), int(y), int(w), int(h)]
            })
            
            # Draw on image
            color = (0, 0, 255) # Red for defects
            cv2.rectangle(annotated, (x, y), (x+w, y+h), color, 3)
            cv2.putText(annotated, f"{label} ({confidence:.2f})", (x, y-10), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
        return results, annotated, aligned

def image_to_base64(img):
    _, buffer = cv2.imencode('.jpg', img)
    return base64.b64encode(buffer).decode('utf-8')
