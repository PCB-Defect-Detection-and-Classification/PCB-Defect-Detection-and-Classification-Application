"""
Module 2: Contour Detection and ROI Extraction

This module implements:
1. Contour detection of defects using OpenCV
2. Bounding box extraction for each defect
3. Cropping individual defect regions
4. Labeling defect ROIs for model training
5. Visualization of defect contours and bounding boxes
"""

import cv2
import numpy as np
from pathlib import Path
from typing import List, Tuple, Dict, Optional
import json
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import shutil

class ROIExtractor:
    """Class for extracting Regions of Interest (ROIs) from defect images."""
    
    def __init__(self, output_dir: str = "module2_outputs"):
        """
        Initialize the ROI extractor.
        
        Args:
            output_dir: Directory to save outputs
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        # Create subdirectories
        (self.output_dir / "cropped_rois").mkdir(exist_ok=True)
        (self.output_dir / "bounding_boxes").mkdir(exist_ok=True)
        (self.output_dir / "contour_visualizations").mkdir(exist_ok=True)
        (self.output_dir / "annotations").mkdir(exist_ok=True)
        (self.output_dir / "labeled_samples").mkdir(exist_ok=True)
    
    def detect_contours(self, binary_image: np.ndarray, 
                       min_area: int = 50,
                       max_area: int = None) -> List[np.ndarray]:
        """
        Detect contours in binary image using OpenCV.
        
        Args:
            binary_image: Binary image (white = defect, black = background)
            min_area: Minimum contour area to consider
            max_area: Maximum contour area to consider (None = no limit)
            
        Returns:
            List of contours
        """
        # Find contours
        contours, hierarchy = cv2.findContours(
            binary_image, 
            cv2.RETR_EXTERNAL, 
            cv2.CHAIN_APPROX_SIMPLE
        )
        
        # Filter contours by area
        valid_contours = []
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= min_area:
                if max_area is None or area <= max_area:
                    valid_contours.append(cnt)
        
        return valid_contours
    
    def extract_bounding_boxes(self, contours: List[np.ndarray], 
                              padding: int = 5) -> List[Tuple[int, int, int, int]]:
        """
        Extract bounding boxes from contours.
        
        Args:
            contours: List of contours
            padding: Padding to add around bounding boxes (pixels)
            
        Returns:
            List of bounding boxes as (x, y, width, height)
        """
        bounding_boxes = []
        
        for contour in contours:
            # Get bounding rectangle
            x, y, w, h = cv2.boundingRect(contour)
            
            # Add padding
            x = max(0, x - padding)
            y = max(0, y - padding)
            w = w + 2 * padding
            h = h + 2 * padding
            
            bounding_boxes.append((x, y, w, h))
        
        return bounding_boxes
    
    def crop_roi(self, image: np.ndarray, bbox: Tuple[int, int, int, int]) -> np.ndarray:
        """
        Crop a region of interest from an image.
        
        Args:
            image: Source image
            bbox: Bounding box as (x, y, width, height)
            
        Returns:
            Cropped image
        """
        x, y, w, h = bbox
        h_img, w_img = image.shape[:2]
        
        # Ensure bounding box is within image bounds
        x = max(0, min(x, w_img - 1))
        y = max(0, min(y, h_img - 1))
        w = min(w, w_img - x)
        h = min(h, h_img - y)
        
        # Crop the region
        roi = image[y:y+h, x:x+w]
        return roi
    
    def get_defect_label(self, image_path: str) -> Optional[str]:
        """
        Extract defect label from image path.
        
        Args:
            image_path: Path to defect image
            
        Returns:
            Defect type label (or None if cannot determine)
        """
        path_str = str(image_path).lower()
        
        # Map defect types
        defect_types = {
            'missing_hole': 'missing_hole',
            'mouse_bite': 'mouse_bite',
            'open_circuit': 'open_circuit',
            'short': 'short',
            'spur': 'spur',
            'spurious_copper': 'spurious_copper'
        }
        
        for key, label in defect_types.items():
            if key in path_str:
                return label
        
        return None
    
    def visualize_contours_and_boxes(self, image: np.ndarray,
                                     contours: List[np.ndarray],
                                     bounding_boxes: List[Tuple[int, int, int, int]],
                                     output_path: str):
        """
        Visualize contours and bounding boxes on the image.
        
        Args:
            image: Original image
            contours: List of contours
            bounding_boxes: List of bounding boxes
            output_path: Path to save visualization
        """
        # Create a copy for drawing
        vis_image = image.copy()
        
        # Convert to RGB if needed
        if len(vis_image.shape) == 2:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_GRAY2BGR)
        elif len(vis_image.shape) == 3:
            vis_image = cv2.cvtColor(vis_image, cv2.COLOR_BGR2RGB)
        
        # Draw contours in green
        cv2.drawContours(vis_image, contours, -1, (0, 255, 0), 2)
        
        # Draw bounding boxes in red
        for i, (x, y, w, h) in enumerate(bounding_boxes):
            cv2.rectangle(vis_image, (x, y), (x + w, y + h), (255, 0, 0), 2)
            # Add label
            cv2.putText(vis_image, f'ROI {i+1}', (x, y-10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 2)
        
        # Save visualization
        plt.figure(figsize=(12, 8))
        plt.imshow(vis_image)
        plt.title(f'Defect Contours and Bounding Boxes ({len(contours)} detected)')
        plt.axis('off')
        plt.tight_layout()
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        plt.close()
    
    def extract_rois_from_binary(self, 
                                 original_image: np.ndarray,
                                 binary_image: np.ndarray,
                                 image_name: str,
                                 defect_label: Optional[str] = None,
                                 min_area: int = 50,
                                 padding: int = 5) -> Dict:
        """
        Extract ROIs from binary image.
        
        Args:
            original_image: Original image
            binary_image: Binary image with defects highlighted
            image_name: Name identifier for the image
            defect_label: Label for the defect type
            min_area: Minimum contour area
            padding: Padding around bounding boxes
            
        Returns:
            Dictionary with extraction results
        """
        # Step 1: Detect contours
        contours = self.detect_contours(binary_image, min_area=min_area)
        
        if not contours:
            return {
                'image_name': image_name,
                'num_contours': 0,
                'num_rois': 0,
                'rois': []
            }
        
        # Step 2: Extract bounding boxes
        bounding_boxes = self.extract_bounding_boxes(contours, padding=padding)
        
        # Step 3: Crop ROIs
        rois = []
        for i, bbox in enumerate(bounding_boxes):
            roi = self.crop_roi(original_image, bbox)
            
            # Calculate contour properties
            contour = contours[i]
            area = cv2.contourArea(contour)
            perimeter = cv2.arcLength(contour, True)
            
            # Get bounding box center
            x, y, w, h = bbox
            center_x = x + w // 2
            center_y = y + h // 2
            
            roi_info = {
                'roi_id': i + 1,
                'bbox': bbox,
                'center': (center_x, center_y),
                'area': float(area),
                'perimeter': float(perimeter),
                'aspect_ratio': float(w / h) if h > 0 else 0.0
            }
            rois.append(roi_info)
        
        # Step 4: Visualize
        vis_path = self.output_dir / "contour_visualizations" / f"{image_name}_contours.jpg"
        self.visualize_contours_and_boxes(original_image, contours, bounding_boxes, str(vis_path))
        
        # Step 5: Save cropped ROIs
        for i, (bbox, roi) in enumerate(zip(bounding_boxes, rois)):
            roi_image = self.crop_roi(original_image, bbox)
            roi_filename = f"{image_name}_roi_{i+1:03d}.jpg"
            roi_path = self.output_dir / "cropped_rois" / roi_filename
            cv2.imwrite(str(roi_path), roi_image)
            rois[i]['file_path'] = str(roi_path)
        
        # Step 6: Save annotation (YOLO format: class_id center_x center_y width height - normalized)
        if defect_label:
            annotation_path = self.output_dir / "annotations" / f"{image_name}.txt"
            img_h, img_w = original_image.shape[:2]
            
            with open(annotation_path, 'w') as f:
                for bbox in bounding_boxes:
                    x, y, w, h = bbox
                    # Normalize coordinates
                    center_x_norm = (x + w/2) / img_w
                    center_y_norm = (y + h/2) / img_h
                    width_norm = w / img_w
                    height_norm = h / img_h
                    
                    # Write annotation (class_id will be determined by label)
                    # For now, using 0 as placeholder
                    f.write(f"0 {center_x_norm:.6f} {center_y_norm:.6f} {width_norm:.6f} {height_norm:.6f}\n")
        
        return {
            'image_name': image_name,
            'defect_label': defect_label,
            'num_contours': len(contours),
            'num_rois': len(rois),
            'rois': rois
        }
    
    def create_labeled_sample_dataset(self, 
                                     roi_data: List[Dict],
                                     defect_label_map: Dict[str, int] = None):
        """
        Create a labeled dataset for training.
        
        Args:
            roi_data: List of ROI extraction results
            defect_label_map: Mapping from defect type to class ID
        """
        if defect_label_map is None:
            defect_label_map = {
                'missing_hole': 0,
                'mouse_bite': 1,
                'open_circuit': 2,
                'short': 3,
                'spur': 4,
                'spurious_copper': 5
            }
        
        # Create labeled samples directory structure
        for label_name, class_id in defect_label_map.items():
            (self.output_dir / "labeled_samples" / label_name).mkdir(exist_ok=True, parents=True)
        
        # Copy and organize ROIs
        labeled_samples = []
        for data in roi_data:
            defect_label = data.get('defect_label')
            if not defect_label or defect_label not in defect_label_map:
                continue
            
            class_id = defect_label_map[defect_label]
            
            for roi_info in data['rois']:
                source_path = Path(roi_info['file_path'])
                if not source_path.exists():
                    continue
                
                # Create destination path
                roi_filename = source_path.name
                dest_dir = self.output_dir / "labeled_samples" / defect_label
                dest_path = dest_dir / roi_filename
                
                # Copy ROI
                shutil.copy2(source_path, dest_path)
                
                labeled_samples.append({
                    'roi_file': str(dest_path),
                    'defect_label': defect_label,
                    'class_id': class_id,
                    'bbox': roi_info['bbox'],
                    'area': roi_info['area']
                })
        
        # Save dataset info
        dataset_info = {
            'total_samples': len(labeled_samples),
            'label_map': defect_label_map,
            'samples_per_class': {}
        }
        
        for label, class_id in defect_label_map.items():
            count = sum(1 for s in labeled_samples if s['defect_label'] == label)
            dataset_info['samples_per_class'][label] = count
        
        info_path = self.output_dir / "labeled_samples" / "dataset_info.json"
        with open(info_path, 'w') as f:
            json.dump(dataset_info, f, indent=2)
        
        print(f"\n✓ Created labeled dataset with {len(labeled_samples)} samples")
        print(f"  Classes: {list(defect_label_map.keys())}")
        for label, count in dataset_info['samples_per_class'].items():
            print(f"    {label}: {count} samples")
        
        return dataset_info


def process_image_for_roi_extraction(
    original_image: np.ndarray,
    binary_image: np.ndarray,
    image_name: str,
    extractor: ROIExtractor,
    defect_label: Optional[str] = None
) -> Dict:
    """
    Process a single image for ROI extraction.
    
    Args:
        original_image: Original image
        binary_image: Binary image with defects
        image_name: Image identifier
        extractor: ROIExtractor instance
        defect_label: Defect type label
        
    Returns:
        Extraction results dictionary
    """
    return extractor.extract_rois_from_binary(
        original_image=original_image,
        binary_image=binary_image,
        image_name=image_name,
        defect_label=defect_label,
        min_area=50,
        padding=10
    )


def evaluate_roi_precision(results: List[Dict]) -> Dict:
    """
    Evaluate ROI detection precision and bounding box accuracy.
    
    Args:
        results: List of extraction results
        
    Returns:
        Evaluation metrics
    """
    total_rois = sum(r['num_rois'] for r in results)
    total_images = len(results)
    
    # Calculate average ROIs per image
    avg_rois_per_image = total_rois / total_images if total_images > 0 else 0
    
    # Calculate average ROI area
    all_areas = []
    for result in results:
        for roi in result['rois']:
            all_areas.append(roi['area'])
    
    avg_area = np.mean(all_areas) if all_areas else 0
    median_area = np.median(all_areas) if all_areas else 0
    
    # Calculate bounding box statistics
    all_aspect_ratios = []
    all_perimeters = []
    for result in results:
        for roi in result['rois']:
            all_aspect_ratios.append(roi['aspect_ratio'])
            all_perimeters.append(roi['perimeter'])
    
    metrics = {
        'total_images_processed': total_images,
        'total_rois_extracted': total_rois,
        'average_rois_per_image': float(avg_rois_per_image),
        'average_roi_area': float(avg_area),
        'median_roi_area': float(median_area),
        'average_aspect_ratio': float(np.mean(all_aspect_ratios)) if all_aspect_ratios else 0.0,
        'average_perimeter': float(np.mean(all_perimeters)) if all_perimeters else 0.0,
        'roi_area_std': float(np.std(all_areas)) if all_areas else 0.0
    }
    
    return metrics


if __name__ == "__main__":
    print("Module 2: ROI Extraction")
    print("This module should be used with Module 1 outputs.")
    print("See run_module2.py for complete pipeline execution.")

