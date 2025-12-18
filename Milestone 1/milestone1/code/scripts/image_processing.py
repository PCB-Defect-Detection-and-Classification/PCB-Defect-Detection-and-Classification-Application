import cv2
import numpy as np
import os
import matplotlib.pyplot as plt
from pathlib import Path
import sys

class PCBImageProcessor:
    def __init__(self, data_path="data/raw"):
        self.data_path = Path(data_path)
        
    def load_image_pair(self, template_path, test_path):
        """Load template and test image pair"""
        template = cv2.imread(template_path, cv2.IMREAD_GRAYSCALE)
        test = cv2.imread(test_path, cv2.IMREAD_GRAYSCALE)
        
        if template is None or test is None:
            print(f"Error loading images: {template_path}, {test_path}")
            return None, None
            
        return template, test
    
    def align_images(self, template, test):
        """Align test image to template using feature matching"""
        # For PCB images, they should already be aligned in the dataset
        # If not, you can add ORB/SIFT feature matching here
        return test  # Return aligned image
    
    def subtract_images(self, template, test):
        """Perform image subtraction to get difference"""
        # Ensure images are same size
        if template.shape != test.shape:
            test = cv2.resize(test, (template.shape[1], template.shape[0]))
        
        # Absolute difference
        diff = cv2.absdiff(template, test)
        return diff
    
    def apply_otsu_threshold(self, diff_image):
        """Apply Otsu's thresholding to difference image"""
        # Apply Gaussian blur to reduce noise
        blurred = cv2.GaussianBlur(diff_image, (5, 5), 0)
        
        # Apply Otsu's thresholding
        _, thresholded = cv2.threshold(blurred, 0, 255, 
                                      cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return thresholded
    
    def apply_morphological_ops(self, binary_image):
        """Apply erosion and dilation to clean up the binary image"""
        kernel = np.ones((3, 3), np.uint8)
        
        # Erosion to remove small noise
        eroded = cv2.erode(binary_image, kernel, iterations=1)
        
        # Dilation to restore defect regions
        dilated = cv2.dilate(eroded, kernel, iterations=2)
        
        return dilated
    
    def process_image_pair(self, template_path, test_path, save_output=False):
        """Complete processing pipeline for one image pair"""
        print(f"Processing: {test_path}")
        
        # 1. Load images
        template, test = self.load_image_pair(template_path, test_path)
        if template is None:
            return None
        
        # 2. Align images (if needed)
        test_aligned = self.align_images(template, test)
        
        # 3. Image subtraction
        diff = self.subtract_images(template, test_aligned)
        
        # 4. Otsu thresholding
        thresholded = self.apply_otsu_threshold(diff)
        
        # 5. Morphological operations
        cleaned = self.apply_morphological_ops(thresholded)
        
        # 6. Save results if requested
        if save_output:
            output_dir = Path("outputs/milestone1")
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Save all intermediate steps
            test_name = Path(test_path).stem
            cv2.imwrite(str(output_dir / f"{test_name}_diff.png"), diff)
            cv2.imwrite(str(output_dir / f"{test_name}_threshold.png"), thresholded)
            cv2.imwrite(str(output_dir / f"{test_name}_cleaned.png"), cleaned)
            
            # Create visualization
            self.visualize_results(template, test_aligned, diff, 
                                 thresholded, cleaned, test_name)
        
        return cleaned
    
    def visualize_results(self, template, test, diff, thresholded, cleaned, name):
        """Create a comprehensive visualization of all steps"""
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        
        images = [template, test, diff, thresholded, cleaned, cleaned]
        titles = ["Template", "Test", "Difference", "Otsu Threshold", 
                 "Morphological Cleaned", "Defect Mask"]
        
        for idx, ax in enumerate(axes.flat):
            if idx < 5:
                ax.imshow(images[idx], cmap='gray')
                ax.set_title(titles[idx])
            else:
                # Overlay defects on test image
                colored_test = cv2.cvtColor(test, cv2.COLOR_GRAY2BGR)
                # Create colored mask (red for defects)
                mask_colored = np.zeros_like(colored_test)
                mask_colored[cleaned == 255] = [0, 0, 255]  # Red color
                # Blend with test image
                overlay = cv2.addWeighted(colored_test, 0.7, mask_colored, 0.3, 0)
                ax.imshow(cv2.cvtColor(overlay, cv2.COLOR_BGR2RGB))
                ax.set_title(titles[idx])
            
            ax.axis('off')
        
        plt.tight_layout()
        plt.savefig(f"outputs/milestone1/{name}_pipeline.png", dpi=150, bbox_inches='tight')
        plt.close()
    
    def batch_process_dataset(self, template_dir, test_dir):
        """Process all image pairs in the dataset"""
        template_dir = Path(template_dir)
        test_dir = Path(test_dir)
        
        # Assuming matching filenames in both directories
        template_files = sorted(template_dir.glob("*.jpg")) + sorted(template_dir.glob("*.png"))
        test_files = sorted(test_dir.glob("*.jpg")) + sorted(test_dir.glob("*.png"))
        
        results = []
        for i, (template_path, test_path) in enumerate(zip(template_files, test_files)):
            if i >= 10:  # Process first 10 for testing
                break
                
            mask = self.process_image_pair(str(template_path), str(test_path), 
                                          save_output=True)
            if mask is not None:
                results.append({
                    'template': str(template_path),
                    'test': str(test_path),
                    'mask': mask
                })
                print(f"Completed {i+1}/{len(template_files)}")
        
        return results

# Utility script
def create_sample_dataset_structure():
    """Create a small sample dataset for testing"""
    import shutil
    
    sample_dir = Path("data/sample")
    sample_dir.mkdir(parents=True, exist_ok=True)
    
    # Copy a few files for testing
    raw_files = list(Path("data/raw").glob("*.*"))[:4]
    for file in raw_files:
        shutil.copy(file, sample_dir / file.name)
    
    print(f"Created sample dataset with {len(raw_files)} files")

if __name__ == "__main__":
    # Initialize processor
    processor = PCBImageProcessor()
    
    # Create outputs directory
    Path("outputs/milestone1").mkdir(parents=True, exist_ok=True)
    
    # Process a sample image pair
    # Update these paths based on your dataset structure
    template_path = "data/raw/template_sample.jpg"  # Your template image
    test_path = "data/raw/test_sample.jpg"          # Your test image
    
    if Path(template_path).exists() and Path(test_path).exists():
        mask = processor.process_image_pair(template_path, test_path, save_output=True)
        print("Processing completed successfully!")
        print(f"Outputs saved in: outputs/milestone1/")
    else:
        print("Sample images not found. Please update paths in the script.")
        
        # Create a test with dummy data to show structure
        print("\nCreating test images to demonstrate the pipeline...")
        # Create dummy images for demonstration
        dummy_template = np.ones((256, 256), dtype=np.uint8) * 128
        dummy_test = dummy_template.copy()
        # Add a simulated defect
        dummy_test[100:120, 100:120] = 200
        
        cv2.imwrite("dummy_template.jpg", dummy_template)
        cv2.imwrite("dummy_test.jpg", dummy_test)
        
        mask = processor.process_image_pair("dummy_template.jpg", "dummy_test.jpg", 
                                          save_output=True)
        print("Demo completed with dummy data.")