import cv2
import numpy as np
from image_processing import PCBImageProcessor

def test_image_subtraction():
    """Test the image subtraction and thresholding pipeline"""
    print("Testing Milestone 1: Image Processing Pipeline")
    print("=" * 50)
    
    # Initialize processor
    processor = PCBImageProcessor()
    
    # Create synthetic test images
    print("\n1. Creating synthetic test images...")
    template = np.ones((300, 300), dtype=np.uint8) * 150
    test = template.copy()
    
    # Add synthetic defects
    test[50:70, 50:70] = 200    # Bright defect
    test[150:170, 200:220] = 50 # Dark defect
    test[230:250, 100:120] = 220 # Another bright defect
    
    # Save synthetic images
    cv2.imwrite("test_template.png", template)
    cv2.imwrite("test_test.png", test)
    
    # Process the images
    print("\n2. Processing image pair...")
    mask = processor.process_image_pair("test_template.png", "test_test.png", 
                                       save_output=True)
    
    if mask is not None:
        # Calculate metrics
        total_pixels = mask.size
        defect_pixels = np.sum(mask == 255)
        defect_percentage = (defect_pixels / total_pixels) * 100
        
        print("\n3. Results:")
        print(f"   - Image size: {mask.shape}")
        print(f"   - Defect pixels detected: {defect_pixels}")
        print(f"   - Defect area percentage: {defect_percentage:.2f}%")
        print(f"   - Expected defects: 3 regions")
        
        # Count connected components
        num_labels, labels = cv2.connectedComponents(mask)
        print(f"   - Connected components found: {num_labels-1}")  # Subtract background
        
        print("\n4. Pipeline completed successfully!")
        print("   Check 'outputs/milestone1/' for visualizations.")
    else:
        print("Error in processing!")

def test_with_actual_dataset():
    """Test with actual PCB dataset"""
    print("\n" + "=" * 50)
    print("Testing with actual dataset structure...")
    
    processor = PCBImageProcessor()
    
    # Update these paths to match your dataset
    # Typical PCB dataset structure:
    # dataset/
    #   ├── template/   # Golden/reference images
    #   └── test/       # Test images with defects
    
    template_dir ="data/raw/template"
    test_dir = "data/raw/test"
    
    import os
    if os.path.exists(template_dir) and os.path.exists(test_dir):
        print(f"Found template directory: {template_dir}")
        print(f"Found test directory: {test_dir}")
        
        # List available files
        template_files = os.listdir(template_dir)[:3]  # First 3
        test_files = os.listdir(test_dir)[:3]
        
        print(f"Sample template files: {template_files}")
        print(f"Sample test files: {test_files}")
        
        # Process first pair if available
        if template_files and test_files:
            template_path = os.path.join(template_dir, template_files[0])
            test_path = os.path.join(test_dir, test_files[0])
            
            if os.path.exists(template_path) and os.path.exists(test_path):
                print(f"\nProcessing: {template_files[0]} and {test_files[0]}")
                mask = processor.process_image_pair(template_path, test_path, 
                                                   save_output=True)
                print("Processing completed!")
            else:
                print("Files not found. Please check paths.")
    else:
        print("Dataset directories not found. Please organize your dataset as:")
        print("data/raw/template/ - for reference images")
        print("data/raw/test/ - for test images")

if __name__ == "__main__":
    test_image_subtraction()
    test_with_actual_dataset()