"""
Milestone 1: Dataset Preparation and Image Processing
Module 1: Dataset Setup and Image Subtraction

This script implements:
1. Dataset inspection and preprocessing
2. Image alignment between template and test images
3. Image subtraction for defect difference maps
4. Otsu thresholding
5. Erosion and dilation filters
6. Contour extraction for defect regions
"""

import os
import cv2
import numpy as np
from pathlib import Path
import yaml
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt
import json

class PCBDefectProcessor:
    """Main class for PCB defect detection using image subtraction method."""
    
    def __init__(self, dataset_path: str, enable_alignment: bool = True):
        """
        Initialize the processor with dataset path.
        
        Args:
            dataset_path: Path to the PCB defect dataset
            enable_alignment: Whether to attempt image alignment (default: True)
        """
        self.dataset_path = Path(dataset_path)
        self.config = self._load_config()
        self.enable_alignment = enable_alignment
        self.output_dir = Path("milestone1_outputs")
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories for outputs
        (self.output_dir / "aligned_images").mkdir(exist_ok=True)
        (self.output_dir / "subtraction_maps").mkdir(exist_ok=True)
        (self.output_dir / "thresholded").mkdir(exist_ok=True)
        (self.output_dir / "filtered").mkdir(exist_ok=True)
        (self.output_dir / "contours").mkdir(exist_ok=True)
        (self.output_dir / "defect_masks").mkdir(exist_ok=True)
        (self.output_dir / "visualizations").mkdir(exist_ok=True)
    
    def _load_config(self) -> dict:
        """Load dataset configuration from data.yaml"""
        yaml_path = self.dataset_path / "data.yaml"
        if yaml_path.exists():
            with open(yaml_path, 'r') as f:
                return yaml.safe_load(f)
        return {}
    
    def inspect_dataset(self) -> dict:
        """
        Inspect the dataset structure and statistics.
        
        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'templates': 0,
            'defect_types': {},
            'total_defect_images': 0
        }
        
        # Check PCB-master structure
        templates_dir = self.dataset_path / "PCB_USED"
        images_dir = self.dataset_path / "images"
        
        if templates_dir.exists():
            stats['templates'] = len(list(templates_dir.glob("*.JPG"))) + len(list(templates_dir.glob("*.jpg")))
        
        if images_dir.exists():
            defect_types = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']
            for defect_type in defect_types:
                defect_dir = images_dir / defect_type
                if defect_dir.exists():
                    count = len(list(defect_dir.glob("*.jpg"))) + len(list(defect_dir.glob("*.JPG")))
                    stats['defect_types'][defect_type] = count
                    stats['total_defect_images'] += count
        
        # Print statistics
        print("=" * 60)
        print("Dataset Inspection Report")
        print("=" * 60)
        print(f"Dataset Path: {self.dataset_path}")
        print(f"\nTemplate Images: {stats['templates']}")
        print(f"Total Defect Images: {stats['total_defect_images']}")
        print(f"\nDefect Types:")
        for defect_type, count in stats['defect_types'].items():
            print(f"  {defect_type}: {count}")
        print("=" * 60)
        
        # Save statistics
        with open(self.output_dir / "dataset_stats.json", 'w') as f:
            json.dump(stats, f, indent=2)
        
        return stats
    
    def align_images(self, template: np.ndarray, test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Align test image to template image using feature matching.
        
        Args:
            template: Template (reference) image
            test: Test image to align
            
        Returns:
            Tuple of (aligned_test_image, transformation_matrix)
        """
        # Convert to grayscale if needed
        if len(template.shape) == 3:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            template_gray = template
            
        if len(test.shape) == 3:
            test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
        else:
            test_gray = test
        
        # Ensure images are same size for comparison
        if template_gray.shape != test_gray.shape:
            test_gray = cv2.resize(test_gray, (template_gray.shape[1], template_gray.shape[0]))
            if len(test.shape) == 3:
                test = cv2.resize(test, (template.shape[1], template.shape[0]))
        
        # Use ORB detector for feature matching
        orb = cv2.ORB_create(nfeatures=3000, scoreType=cv2.ORB_HARRIS_SCORE)
        
        # Find keypoints and descriptors
        kp1, des1 = orb.detectAndCompute(template_gray, None)
        kp2, des2 = orb.detectAndCompute(test_gray, None)
        
        if des1 is None or des2 is None or len(des1) < 4 or len(des2) < 4:
            print("Warning: Not enough features detected. Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Match features using FLANN or BFMatcher with better filtering
        if len(des1) >= 2 and len(des2) >= 2:
            # Use ratio test for better matching
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=False)
            raw_matches = bf.knnMatch(des1, des2, k=2)
            
            # Apply Lowe's ratio test
            good_matches = []
            for match_pair in raw_matches:
                if len(match_pair) == 2:
                    m, n = match_pair
                    if m.distance < 0.75 * n.distance:  # Lowe's ratio test
                        good_matches.append(m)
        else:
            bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
            good_matches = bf.match(des1, des2)
        
        if len(good_matches) < 10:
            print(f"Warning: Only {len(good_matches)} good matches found. Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Sort matches by distance and take best ones
        good_matches = sorted(good_matches, key=lambda x: x.distance)[:100]
        
        # Extract matched points
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        
        # Find homography with stricter parameters
        M, mask = cv2.findHomography(
            dst_pts, src_pts, 
            method=cv2.RANSAC,
            ransacReprojThreshold=3.0,  # Stricter threshold
            maxIters=2000,
            confidence=0.99
        )
        
        if M is None:
            print("Warning: Homography calculation failed. Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Validate homography - check if transformation is reasonable
        # Calculate rotation angle from homography matrix
        rotation_angle = np.arctan2(M[0, 1], M[0, 0]) * 180 / np.pi
        
        # Check if rotation is too extreme (>45 degrees suggests wrong alignment)
        if abs(rotation_angle) > 45:
            print(f"Warning: Excessive rotation detected ({rotation_angle:.1f}°). Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Check if scale change is too extreme
        scale_x = np.sqrt(M[0, 0]**2 + M[0, 1]**2)
        scale_y = np.sqrt(M[1, 0]**2 + M[1, 1]**2)
        if scale_x < 0.5 or scale_x > 2.0 or scale_y < 0.5 or scale_y > 2.0:
            print(f"Warning: Extreme scale change detected ({scale_x:.2f}, {scale_y:.2f}). Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Count inliers
        inliers = np.sum(mask)
        if inliers < len(good_matches) * 0.3:  # Less than 30% inliers
            print(f"Warning: Too few inliers ({inliers}/{len(good_matches)}). Skipping alignment.")
            return test, np.eye(2, 3, dtype=np.float32)
        
        # Warp test image to align with template
        h, w = template_gray.shape
        aligned_test = cv2.warpPerspective(test, M, (w, h), flags=cv2.INTER_LINEAR, 
                                          borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        
        print(f"  Alignment successful: {inliers}/{len(good_matches)} inliers, rotation: {rotation_angle:.1f}°")
        
        return aligned_test, M
    
    def preprocess_image_pair(self, template_path: str, test_path: str) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess image pairs (template and test).
        
        Args:
            template_path: Path to template image
            test_path: Path to test image
            
        Returns:
            Tuple of (template_image, test_image) as numpy arrays
        """
        template = cv2.imread(template_path)
        test = cv2.imread(test_path)
        
        if template is None or test is None:
            raise ValueError(f"Could not load images from {template_path} or {test_path}")
        
        # Resize if different sizes
        if template.shape[:2] != test.shape[:2]:
            test = cv2.resize(test, (template.shape[1], template.shape[0]))
        
        return template, test
    
    def image_subtraction(self, template: np.ndarray, test: np.ndarray) -> np.ndarray:
        """
        Apply image subtraction to obtain defect difference map.
        
        Args:
            template: Template (reference) image
            test: Test image (potentially with defects)
            
        Returns:
            Difference map highlighting defects
        """
        # Convert to grayscale
        if len(template.shape) == 3:
            template_gray = cv2.cvtColor(template, cv2.COLOR_BGR2GRAY)
        else:
            template_gray = template
            
        if len(test.shape) == 3:
            test_gray = cv2.cvtColor(test, cv2.COLOR_BGR2GRAY)
        else:
            test_gray = test
        
        # Normalize images
        template_norm = template_gray.astype(np.float32)
        test_norm = test_gray.astype(np.float32)
        
        # Compute absolute difference
        diff = cv2.absdiff(template_norm, test_norm)
        
        # Apply Gaussian blur to reduce noise
        diff_blurred = cv2.GaussianBlur(diff, (5, 5), 0)
        
        return diff_blurred.astype(np.uint8)
    
    def otsu_thresholding(self, diff_map: np.ndarray) -> Tuple[np.ndarray, float]:
        """
        Apply Otsu's thresholding method to the difference map.
        
        Args:
            diff_map: Difference map from image subtraction
            
        Returns:
            Tuple of (binary_image, threshold_value)
        """
        # Apply Otsu's thresholding
        threshold_value, binary = cv2.threshold(
            diff_map, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )
        
        return binary, threshold_value
    
    def morphological_filters(self, binary: np.ndarray, 
                             erosion_iterations: int = 1,
                             dilation_iterations: int = 2) -> np.ndarray:
        """
        Apply erosion and dilation filters to clean up the binary image.
        
        Args:
            binary: Binary image from thresholding
            erosion_iterations: Number of erosion iterations
            dilation_iterations: Number of dilation iterations
            
        Returns:
            Filtered binary image
        """
        # Create a kernel for morphological operations
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        
        # Apply erosion to remove noise
        eroded = cv2.erode(binary, kernel, iterations=erosion_iterations)
        
        # Apply dilation to connect nearby regions
        dilated = cv2.dilate(eroded, kernel, iterations=dilation_iterations)
        
        return dilated
    
    def extract_contours(self, filtered_binary: np.ndarray, 
                        min_area: int = 50) -> List[np.ndarray]:
        """
        Extract contours from the filtered binary image.
        
        Args:
            filtered_binary: Filtered binary image
            min_area: Minimum contour area to consider
            
        Returns:
            List of contours (numpy arrays)
        """
        # Find contours
        contours, hierarchy = cv2.findContours(
            filtered_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter contours by area
        valid_contours = [cnt for cnt in contours if cv2.contourArea(cnt) >= min_area]
        
        return valid_contours
    
    def create_defect_mask(self, shape: Tuple[int, int], contours: List[np.ndarray]) -> np.ndarray:
        """
        Create a defect mask from contours.
        
        Args:
            shape: Shape of the mask (height, width)
            contours: List of contours
            
        Returns:
            Binary mask with defect regions
        """
        mask = np.zeros(shape, dtype=np.uint8)
        cv2.drawContours(mask, contours, -1, 255, -1)  # Fill contours
        return mask
    
    def visualize_results(self, template: np.ndarray, test: np.ndarray,
                         aligned_test: np.ndarray, diff_map: np.ndarray,
                         binary: np.ndarray, filtered: np.ndarray,
                         contours: List[np.ndarray], output_path: str):
        """
        Create comprehensive visualization of all processing steps.
        
        Args:
            template: Original template image
            test: Original test image
            aligned_test: Aligned test image
            diff_map: Difference map
            binary: Binary image after thresholding
            filtered: Filtered binary image
            contours: Detected contours
            output_path: Path to save the visualization
        """
        fig, axes = plt.subplots(2, 4, figsize=(20, 10))
        
        # Row 1: Original images and alignment
        axes[0, 0].imshow(cv2.cvtColor(template, cv2.COLOR_BGR2RGB))
        axes[0, 0].set_title('Template Image')
        axes[0, 0].axis('off')
        
        axes[0, 1].imshow(cv2.cvtColor(test, cv2.COLOR_BGR2RGB))
        axes[0, 1].set_title('Test Image (Original)')
        axes[0, 1].axis('off')
        
        axes[0, 2].imshow(cv2.cvtColor(aligned_test, cv2.COLOR_BGR2RGB))
        axes[0, 2].set_title('Test Image (Aligned)')
        axes[0, 2].axis('off')
        
        axes[0, 3].imshow(diff_map, cmap='gray')
        axes[0, 3].set_title('Difference Map')
        axes[0, 3].axis('off')
        
        # Row 2: Processing steps
        axes[1, 0].imshow(binary, cmap='gray')
        axes[1, 0].set_title('After Otsu Thresholding')
        axes[1, 0].axis('off')
        
        axes[1, 1].imshow(filtered, cmap='gray')
        axes[1, 1].set_title('After Morphological Filters')
        axes[1, 1].axis('off')
        
        # Create contour visualization
        contour_img = template.copy()
        cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
        axes[1, 2].imshow(cv2.cvtColor(contour_img, cv2.COLOR_BGR2RGB))
        axes[1, 2].set_title(f'Contours ({len(contours)} detected)')
        axes[1, 2].axis('off')
        
        # Defect mask overlay
        mask = self.create_defect_mask(template.shape[:2], contours)
        overlay = template.copy()
        overlay[mask > 0] = [0, 255, 0]  # Green overlay for defects
        blended = cv2.addWeighted(template, 0.7, overlay, 0.3, 0)
        axes[1, 3].imshow(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))
        axes[1, 3].set_title('Defect Highlight')
        axes[1, 3].axis('off')
        
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def process_image_pair(self, template_path: str, test_path: str, 
                          output_name: str) -> dict:
        """
        Complete processing pipeline for a template-test image pair.
        
        Args:
            template_path: Path to template image
            test_path: Path to test image
            output_name: Base name for output files
            
        Returns:
            Dictionary with processing results and statistics
        """
        print(f"\nProcessing: {output_name}")
        print("-" * 60)
        
        # Step 1: Load and preprocess
        template, test = self.preprocess_image_pair(template_path, test_path)
        print("✓ Images loaded and preprocessed")
        
        # Step 2: Align images (if enabled)
        if self.enable_alignment:
            aligned_test, transform = self.align_images(template, test)
            print("✓ Images processed for alignment")
        else:
            aligned_test = test.copy()
            # Ensure same size
            if aligned_test.shape[:2] != template.shape[:2]:
                aligned_test = cv2.resize(aligned_test, (template.shape[1], template.shape[0]))
            print("✓ Alignment skipped (disabled)")
        
        # Save aligned image
        cv2.imwrite(
            str(self.output_dir / "aligned_images" / f"{output_name}_aligned.jpg"),
            aligned_test
        )
        
        # Step 3: Image subtraction
        diff_map = self.image_subtraction(template, aligned_test)
        print("✓ Image subtraction completed")
        
        # Save difference map
        cv2.imwrite(
            str(self.output_dir / "subtraction_maps" / f"{output_name}_diff.jpg"),
            diff_map
        )
        
        # Step 4: Otsu thresholding
        binary, threshold_value = self.otsu_thresholding(diff_map)
        print(f"✓ Otsu thresholding completed (threshold: {threshold_value:.2f})")
        
        # Save thresholded image
        cv2.imwrite(
            str(self.output_dir / "thresholded" / f"{output_name}_binary.jpg"),
            binary
        )
        
        # Step 5: Morphological filters
        filtered = self.morphological_filters(binary)
        print("✓ Morphological filtering completed")
        
        # Save filtered image
        cv2.imwrite(
            str(self.output_dir / "filtered" / f"{output_name}_filtered.jpg"),
            filtered
        )
        
        # Step 6: Contour extraction
        contours = self.extract_contours(filtered)
        print(f"✓ Contour extraction completed ({len(contours)} contours found)")
        
        # Create contour visualization
        contour_img = aligned_test.copy()
        cv2.drawContours(contour_img, contours, -1, (0, 255, 0), 2)
        cv2.imwrite(
            str(self.output_dir / "contours" / f"{output_name}_contours.jpg"),
            contour_img
        )
        
        # Step 7: Create defect mask
        mask = self.create_defect_mask(template.shape[:2], contours)
        cv2.imwrite(
            str(self.output_dir / "defect_masks" / f"{output_name}_mask.jpg"),
            mask
        )
        
        # Step 8: Visualize all results
        viz_path = self.output_dir / "visualizations" / f"{output_name}_complete.jpg"
        self.visualize_results(
            template, test, aligned_test, diff_map, binary, 
            filtered, contours, str(viz_path)
        )
        print(f"✓ Complete visualization saved")
        
        # Compile results
        results = {
            'output_name': output_name,
            'threshold_value': float(threshold_value),
            'num_contours': len(contours),
            'contour_areas': [float(cv2.contourArea(c)) for c in contours],
            'defect_pixels': int(np.sum(mask > 0)),
            'total_pixels': int(mask.size),
            'defect_percentage': float(np.sum(mask > 0) / mask.size * 100)
        }
        
        return results


def find_image_pairs(dataset_path: str = "PCB-master/PCB_DATASET") -> List[Tuple[str, str]]:
    """
    Find template-test image pairs in the PCB-master dataset.
    
    Strategy:
    - PCB_USED folder contains template images (01.JPG, 04.JPG, etc.)
    - images folder contains defect images organized by defect type
    - Defect images named like: 01_mouse_bite_01.jpg (01 = template ID)
    - Match defect images to their corresponding template
    
    Args:
        dataset_path: Path to PCB_DATASET folder
        
    Returns:
        List of (template_path, test_path) tuples
    """
    dataset_path = Path(dataset_path)
    pairs = []
    
    # Get template images
    templates_dir = dataset_path / "PCB_USED"
    if not templates_dir.exists():
        print(f"Template directory not found: {templates_dir}")
        return pairs
    
    # Get all template images
    template_files = sorted(templates_dir.glob("*.JPG")) + sorted(templates_dir.glob("*.jpg"))
    
    if not template_files:
        print("No template images found in PCB_USED")
        return pairs
    
    # Create mapping of template ID to template path
    template_map = {}
    for template_path in template_files:
        template_id = template_path.stem  # e.g., "01"
        template_map[template_id] = str(template_path)
    
    # Get defect images from each defect type folder
    images_dir = dataset_path / "images"
    if not images_dir.exists():
        print(f"Images directory not found: {images_dir}")
        return pairs
    
    defect_types = ['Missing_hole', 'Mouse_bite', 'Open_circuit', 'Short', 'Spur', 'Spurious_copper']
    
    for defect_type in defect_types:
        defect_dir = images_dir / defect_type
        if not defect_dir.exists():
            continue
        
        # Get all defect images for this type
        defect_images = sorted(defect_dir.glob("*.jpg")) + sorted(defect_dir.glob("*.JPG"))
        
        for defect_path in defect_images:
            # Extract template ID from filename (e.g., "01_mouse_bite_01.jpg" -> "01")
            name_parts = defect_path.stem.split('_')
            if len(name_parts) >= 1:
                template_id = name_parts[0]
                
                # Check if we have a matching template
                if template_id in template_map:
                    template_path = template_map[template_id]
                    pairs.append((template_path, str(defect_path)))
    
    print(f"Found {len(pairs)} template-defect image pairs")
    return pairs


def main():
    """Main function to run Milestone 1 processing."""
    # Initialize processor (using PCB-master dataset structure)
    dataset_path = "PCB-master/PCB_DATASET"
    processor = PCBDefectProcessor(dataset_path, enable_alignment=True)
    
    # Step 1: Inspect dataset (skip for now, focus on processing)
    print("\n" + "="*60)
    print("STEP 1: Finding Image Pairs")
    print("="*60)
    
    # Find image pairs from PCB-master dataset
    pairs = find_image_pairs(dataset_path)
    
    if not pairs:
        print("✗ No image pairs found!")
        return
    
    print(f"✓ Found {len(pairs)} image pairs")
    
    # Step 2: Process sample image pairs
    print("\n" + "="*60)
    print("STEP 2: Processing Image Pairs")
    print("="*60)
    
    # Process first 5 pairs
    num_samples = min(5, len(pairs))
    all_results = []
    
    for i, (template_path, test_path) in enumerate(pairs[:num_samples]):
        template_name = Path(template_path).stem
        test_name = Path(test_path).name.replace('.jpg', '').replace('.JPG', '')
        output_name = f"sample_{i+1:02d}"
        
        try:
            results = processor.process_image_pair(
                template_path, test_path, output_name
            )
            all_results.append(results)
        except Exception as e:
            print(f"✗ Error processing pair {i+1}: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save all results
    if all_results:
        results_file = processor.output_dir / "processing_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
    
    print("\n" + "="*60)
    print("MILESTONE 1 COMPLETED")
    print("="*60)
    print(f"Processed {len(all_results)} image pairs")
    print(f"Output directory: {processor.output_dir}")
    if all_results:
        print(f"Results saved to: {results_file}")
    print("\nGenerated outputs:")
    print("  - Aligned images")
    print("  - Subtraction maps")
    print("  - Thresholded images")
    print("  - Filtered images")
    print("  - Contour visualizations")
    print("  - Defect masks")
    print("  - Complete visualizations")


if __name__ == "__main__":
    main()
