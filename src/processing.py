import cv2
import numpy as np
import os

def subtract_and_threshold(template, test):
    # Ensure images are same size
    if template.shape != test.shape:
        test = cv2.resize(test, (template.shape[1], template.shape[0]))
    
    # Calculate difference
    diff = cv2.absdiff(test, template)
    
    # Apply threshold
    _, thresh = cv2.threshold(diff, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    
    # Clean up noise
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)
    
    return diff, thresh, clean

def load_images(template_path, test_path):
    if not os.path.exists(template_path):
        raise FileNotFoundError(f"Template not found: {template_path}")
    
    if not os.path.exists(test_path):
        raise FileNotFoundError(f"Test image not found: {test_path}")
    
    template = cv2.imread(template_path, 0)
    test = cv2.imread(test_path, 0)
    
    if template is None or test is None:
        raise ValueError("Could not load images")
    
    return template, test

def save_masks(thresh, clean, output_dir, image_name=""):
    os.makedirs(output_dir, exist_ok=True)
    
    if image_name:
        thresh_name = f"{image_name}_threshold.png"
        clean_name = f"{image_name}_clean.png"
    else:
        thresh_name = "threshold_mask.png"
        clean_name = "clean_mask.png"
    
    cv2.imwrite(os.path.join(output_dir, thresh_name), thresh)
    cv2.imwrite(os.path.join(output_dir, clean_name), clean)
