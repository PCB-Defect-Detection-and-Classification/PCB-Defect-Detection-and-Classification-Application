import cv2
import numpy as np
import os
from pathlib import Path

class ContourDetector:
    def __init__(self):
        self.min_area = 50
        
    def find_contours(self, mask_image):
        contours, _ = cv2.findContours(mask_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        filtered = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area > self.min_area:
                filtered.append(contour)
        return filtered
    
    def draw_bounding_boxes(self, original_image, contours):
        if len(original_image.shape) == 2:
            output_image = cv2.cvtColor(original_image, cv2.COLOR_GRAY2BGR)
        else:
            output_image = original_image.copy()
        
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            cv2.rectangle(output_image, (x, y), (x+w, y+h), (0, 255, 0), 2)
            cv2.putText(output_image, f"Defect {i+1}", (x, y-10), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
        
        return output_image
    
    def extract_defect_patches(self, original_image, contours):
        Path("dataset/raw").mkdir(parents=True, exist_ok=True)
        
        patches = []
        for i, contour in enumerate(contours):
            x, y, w, h = cv2.boundingRect(contour)
            roi = original_image[y:y+h, x:x+w]
            resized = cv2.resize(roi, (128, 128))
            filename = f"defect_{i+1:03d}.png"
            cv2.imwrite(f"dataset/raw/{filename}", resized)
            patches.append(filename)
            print(f"  ✓ Saved {filename}")
        
        return patches
    
    def process_image(self, original_path, mask_path):
        original = cv2.imread(original_path, cv2.IMREAD_GRAYSCALE)
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
        
        contours = self.find_contours(mask)
        print(f"Found {len(contours)} defects")
        
        annotated = self.draw_bounding_boxes(original, contours)
        patches = self.extract_defect_patches(original, contours)
        
        Path("outputs").mkdir(exist_ok=True)
        cv2.imwrite("outputs/annotated.png", annotated)
        
        return contours, patches

def test_contour_detection():
    print("Testing Contour Detection...")
    
    detector = ContourDetector()
    
    mask = np.zeros((300, 300), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (100, 100), 255, -1)
    cv2.circle(mask, (200, 100), 30, 255, -1)
    
    original = np.ones((300, 300), dtype=np.uint8) * 150
    
    cv2.imwrite("test_original.png", original)
    cv2.imwrite("test_mask.png", mask)
    
    contours, patches = detector.process_image("test_original.png", "test_mask.png")
    
    print(f"\n✅ Test Complete!")
    print(f"   Defects found: {len(contours)}")
    print(f"   Patches saved: {len(patches)}")
    
    os.remove("test_original.png")
    os.remove("test_mask.png")

if __name__ == "__main__":
    test_contour_detection()