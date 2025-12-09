import os
import sys
sys.path.append('src')

from src.processing import load_images, subtract_and_threshold, save_masks
from src.extraction import process_image_pair
from src.utils import scan_dataset, find_template, check_templates

def process_single_pair(template_path, test_path, output_dir="output"):
    try:
        result = process_image_pair(template_path, test_path, output_dir)
        print(f"Processed: {os.path.basename(test_path)}")
        return True
    except Exception as e:
        print(f"Error processing {os.path.basename(test_path)}: {e}")
        return False

def process_full_dataset(dataset_path, output_dir="output"):
    # Try both template directory structures
    templates_dir_1 = os.path.join(dataset_path, "PCB_USED")  # Original structure
    templates_dir_2 = os.path.join(dataset_path, "template")   # Friend's structure
    
    if os.path.exists(templates_dir_1):
        templates_dir = templates_dir_1
    elif os.path.exists(templates_dir_2):
        templates_dir = templates_dir_2
    else:
        print(f"Templates directory not found. Tried:")
        print(f"  - {templates_dir_1}")
        print(f"  - {templates_dir_2}")
        return False
    
    # Scan dataset
    dataset = scan_dataset(dataset_path)
    if not dataset:
        print("No images found in dataset")
        return False
    
    # Check for missing templates
    missing = check_templates(dataset, templates_dir)
    if missing:
        print(f"Missing templates: {missing}")
        return False
    
    # Process images
    total_processed = 0
    total_images = sum(len(images) for images in dataset.values())
    
    print(f"Processing {total_images} images...")
    
    for defect_class, images in dataset.items():
        print(f"\nProcessing {defect_class} ({len(images)} images)")
        
        for img_info in images:
            template_path = find_template(img_info['template_id'], templates_dir)
            if template_path:
                success = process_single_pair(template_path, img_info['path'], output_dir)
                if success:
                    total_processed += 1
    
    print(f"\nCompleted: {total_processed}/{total_images} images processed")
    return True

def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='PCB Defect Detection')
    parser.add_argument('--dataset', type=str, help='Path to dataset directory')
    parser.add_argument('--template', type=str, help='Path to template image')
    parser.add_argument('--test', type=str, help='Path to test image')
    parser.add_argument('--output', type=str, default='output', help='Output directory')
    
    args = parser.parse_args()
    
    if args.template and args.test:
        # Single image mode
        process_single_pair(args.template, args.test, args.output)
    elif args.dataset:
        # Dataset mode
        process_full_dataset(args.dataset, args.output)
    else:
        # Try to find dataset automatically
        common_paths = [
            "PCB_DATASET", "PCB_USED",           # Both structures
            "../PCB_DATASET", "../PCB_USED", 
            "../../PCB_DATASET", "../../PCB_USED",
            "/content/drive/MyDrive/PCB_USED"    # Google Colab
        ]
        
        for path in common_paths:
            if os.path.exists(path):
                print(f"Found dataset at: {path}")
                process_full_dataset(path, args.output)
                return
        
        print("No dataset found. Usage:")
        print("  python main.py --dataset /path/to/dataset")
        print("  python main.py --template template.jpg --test test.jpg")

if __name__ == "__main__":
    main()
