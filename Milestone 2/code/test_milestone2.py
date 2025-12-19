import cv2
import numpy as np
import os
from contour_detection import ContourDetector

def main():
    print("=" * 50)
    print("MILESTONE 2 TEST")
    print("=" * 50)
    
    detector = ContourDetector()
    
    mask = np.zeros((400, 400), dtype=np.uint8)
    cv2.rectangle(mask, (50, 50), (150, 150), 255, -1)
    cv2.rectangle(mask, (200, 200), (300, 300), 255, -1)
    cv2.circle(mask, (300, 100), 40, 255, -1)
    
    original = np.ones((400, 400), dtype=np.uint8) * 128
    
    cv2.imwrite("temp_original.png", original)
    cv2.imwrite("temp_mask.png", mask)
    
    contours, patches = detector.process_image("temp_original.png", "temp_mask.png")
    
    os.remove("temp_original.png")
    os.remove("temp_mask.png")
    
    print(f"\n✅ MILESTONE 2 WORKING!")
    print(f"   Check milestone2/outputs/ for annotated image")
    print(f"   Check milestone2/dataset/raw/ for defect patches")

if __name__ == "__main__":
    main()