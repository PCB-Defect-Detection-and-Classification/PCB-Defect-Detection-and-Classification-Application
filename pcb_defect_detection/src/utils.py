import os
import re
import glob

def find_template(template_id, templates_dir):
    extensions = ['.JPG', '.jpg', '.PNG', '.png']
    
    # Try different formats: original, zero-padded to 2 digits
    formats = [template_id, f"{int(template_id):02d}"]
    
    for fmt in formats:
        for ext in extensions:
            path = os.path.join(templates_dir, f"{fmt}{ext}")
            if os.path.exists(path):
                return path
    return None

def parse_filename(filename):
    # Extract template ID and defect class from filename
    # Format: 12_missing_hole_08.jpg
    name = os.path.splitext(filename)[0]
    parts = name.split('_')
    
    if len(parts) >= 2:
        template_id = parts[0]
        defect_class = '_'.join(parts[1:-1]) if len(parts) > 2 else parts[1]
        return template_id, defect_class
    
    return "unknown", "unknown"

def get_image_files(directory):
    image_files = []
    extensions = ['*.jpg', '*.JPG', '*.png', '*.PNG', '*.jpeg', '*.JPEG']
    
    for ext in extensions:
        image_files.extend(glob.glob(os.path.join(directory, ext)))
    
    return image_files

def scan_dataset(dataset_path):
    # Try both structures: organized by class vs all in one folder
    images_dir = os.path.join(dataset_path, "images")
    test_dir = os.path.join(dataset_path, "test")
    
    dataset = {}
    
    # Structure 1: images/ with subfolders by defect class
    if os.path.exists(images_dir):
        defect_dirs = [d for d in os.listdir(images_dir) 
                       if os.path.isdir(os.path.join(images_dir, d))]
        
        for defect_class in defect_dirs:
            class_dir = os.path.join(images_dir, defect_class)
            image_files = get_image_files(class_dir)
            
            class_data = []
            for img_path in image_files:
                filename = os.path.basename(img_path)
                template_id, _ = parse_filename(filename)
                
                class_data.append({
                    'filename': filename,
                    'path': img_path,
                    'template_id': template_id,
                    'defect_class': defect_class
                })
            
            if class_data:
                dataset[defect_class] = class_data
    
    # Structure 2: test/ with all files mixed (need to organize by filename)
    elif os.path.exists(test_dir):
        image_files = get_image_files(test_dir)
        
        for img_path in image_files:
            filename = os.path.basename(img_path)
            template_id, defect_class = parse_filename(filename)
            
            if defect_class not in dataset:
                dataset[defect_class] = []
            
            dataset[defect_class].append({
                'filename': filename,
                'path': img_path,
                'template_id': template_id,
                'defect_class': defect_class
            })
    
    return dataset

def check_templates(dataset, templates_dir):
    missing = []
    template_ids = set()
    
    for defect_class, images in dataset.items():
        for img in images:
            template_ids.add(img['template_id'])
    
    for template_id in template_ids:
        if not find_template(template_id, templates_dir):
            missing.append(template_id)
    
    return missing