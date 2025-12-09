import cv2
import os

def extract_roi(clean_mask, test_img, save_dir, cls, tpl_id):
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    os.makedirs(save_dir, exist_ok=True)
    
    output = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)
    
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < 50:  # Skip small noise
            continue
            
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        roi = test_img[y:y+h, x:x+w]
        cv2.imwrite(f"{save_dir}/{tpl_id}_{cls}_{i}.png", roi)
    
    return output

def process_image_pair(template_path, test_path, output_dir):
    from .processing import load_images, subtract_and_threshold, save_masks
    
    # Load images
    template, test = load_images(template_path, test_path)
    
    # Process
    diff, thresh, clean = subtract_and_threshold(template, test)
    
    # Save masks
    masks_dir = os.path.join(output_dir, "masks")
    save_masks(thresh, clean, masks_dir)
    
    # Extract defects
    cropped_dir = os.path.join(output_dir, "cropped")
    
    # Extract template ID and defect class from filename
    test_filename = os.path.basename(test_path)
    parts = test_filename.split('_')
    template_id = parts[0] if parts else "unknown"
    defect_class = parts[1] if len(parts) > 1 else "unknown"
    
    output_img = extract_roi(clean, test, cropped_dir, defect_class, template_id)
    
    # Save result image
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    cv2.imwrite(os.path.join(results_dir, f"{template_id}_{defect_class}_result.png"), output_img)
    
    return output_img
