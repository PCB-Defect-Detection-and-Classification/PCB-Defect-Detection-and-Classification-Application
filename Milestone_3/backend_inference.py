"""
Milestone 3 - Module 6: Backend Inference Pipeline
Complete backend logic for image processing and model inference
"""

import cv2
import numpy as np
import os
import sys
from pathlib import Path
import json
from typing import Dict, List, Tuple, Optional, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add project root to path BEFORE importing project modules
project_root = Path(__file__).parent.parent
pcb_detection_root = project_root / "pcb_defect_detection"
sys.path.insert(0, str(pcb_detection_root))
sys.path.insert(0, str(project_root))

from src.processing import load_images, subtract_and_threshold
from src.extraction import extract_roi
from src.utils import parse_filename

class DefectDetector:
    """
    Backend inference engine for PCB defect detection and classification
    """
    
    def __init__(self, model_path: Optional[str] = None, min_area: int = 50):
        """
        Initialize the defect detector
        
        Args:
            model_path: Path to trained classification model (.h5 or .keras)
            min_area: Minimum contour area to consider as defect
        """
        self.model = None
        self.model_path = model_path
        self.min_area = min_area
        self.class_names = []
        
        if model_path and os.path.exists(model_path):
            self.load_model(model_path)
    
    def load_model(self, model_path: str):
        """Load trained classification model"""
        try:
            import tensorflow as tf
            
            self.model = tf.keras.models.load_model(model_path)
            logger.info(f"Model loaded successfully from {model_path}")
            
            # Try to load class names
            model_dir = os.path.dirname(model_path)
            class_names_path = os.path.join(model_dir, "class_names.json")
            
            if os.path.exists(class_names_path):
                with open(class_names_path, 'r') as f:
                    self.class_names = json.load(f)
                logger.info(f"Loaded {len(self.class_names)} class names")
            else:
                logger.warning("Class names file not found. Using default labels.")
                self.class_names = [f"Class_{i}" for i in range(self.model.output_shape[-1])]
                
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            self.model = None
    
    def detect_defects(
        self,
        template_img: np.ndarray,
        test_img: np.ndarray
    ) -> Tuple[List[Tuple[int, int, int, int]], List[np.ndarray], Dict]:
        """
        Detect defects in test image using template comparison
        
        Args:
            template_img: Reference PCB image (grayscale)
            test_img: Test PCB image (grayscale)
            
        Returns:
            boxes: List of bounding boxes [(x, y, w, h), ...]
            rois: List of extracted defect regions
            metadata: Processing metadata
        """
        # Perform image subtraction and thresholding
        diff, thresh, clean = subtract_and_threshold(template_img, test_img)
        
        # Find contours (defects)
        contours, _ = cv2.findContours(
            clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        
        boxes = []
        rois = []
        
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area >= self.min_area:
                x, y, w, h = cv2.boundingRect(cnt)
                # Extract ROI with bounds checking
                roi = test_img[y:y+h, x:x+w]
                # Only add if ROI is valid
                if roi.size > 0 and roi.shape[0] > 0 and roi.shape[1] > 0:
                    boxes.append((x, y, w, h))
                    rois.append(roi)
        
        metadata = {
            'total_defects': len(boxes),
            'total_contours': len(contours),
            'filtered_small': len(contours) - len(boxes),
            'processing_steps': ['subtraction', 'thresholding', 'morphology', 'contour_detection']
        }
        
        return boxes, rois, metadata
    
    def classify_defects(
        self,
        rois: List[np.ndarray],
        target_size: Tuple[int, int] = (64, 64)
    ) -> Tuple[List[str], List[float]]:
        """
        Classify detected defects using trained model
        
        Args:
            rois: List of defect region images
            target_size: Input size for model
            
        Returns:
            labels: Predicted class labels
            confidences: Prediction confidences
        """
        if not self.model or not rois:
            return [], []
        
        try:
            labels = []
            confidences = []
            
            for roi in rois:
                # Preprocess ROI
                roi_resized = cv2.resize(roi, target_size)
                
                # Normalize
                roi_normalized = roi_resized.astype('float32') / 255.0
                
                # Add batch and channel dimensions
                if len(roi_normalized.shape) == 2:
                    roi_normalized = np.expand_dims(roi_normalized, axis=-1)
                roi_batch = np.expand_dims(roi_normalized, axis=0)
                
                # Predict
                predictions = self.model.predict(roi_batch, verbose=0)
                class_idx = np.argmax(predictions[0])
                confidence = float(predictions[0][class_idx])
                
                # Get label
                if self.class_names:
                    label = self.class_names[class_idx]
                else:
                    label = f"Class_{class_idx}"
                
                labels.append(label)
                confidences.append(confidence)
            
            return labels, confidences
            
        except Exception as e:
            logger.error(f"Classification error: {e}")
            return [], []
    
    def process_image_pair(
        self,
        template_path: str,
        test_path: str,
        classify: bool = True
    ) -> Dict[str, Any]:
        """
        Complete pipeline: detection + classification
        
        Args:
            template_path: Path to template image
            test_path: Path to test image
            classify: Whether to classify detected defects
            
        Returns:
            results: Dictionary with detection and classification results
        """
        try:
            # Load images
            template_img, test_img = load_images(template_path, test_path)
            
            # Detect defects
            boxes, rois, metadata = self.detect_defects(template_img, test_img)
            
            # Classify if model available and requested
            labels = []
            confidences = []
            
            if classify and self.model and rois:
                labels, confidences = self.classify_defects(rois)
            
            # Prepare results
            results = {
                'success': True,
                'template_path': template_path,
                'test_path': test_path,
                'boxes': boxes,
                'rois': rois,
                'labels': labels,
                'confidences': confidences,
                'metadata': metadata,
                'num_defects': len(boxes)
            }
            
            return results
            
        except Exception as e:
            logger.error(f"Processing error: {e}")
            return {
                'success': False,
                'error': str(e),
                'template_path': template_path,
                'test_path': test_path
            }
    
    def annotate_image(
        self,
        image: np.ndarray,
        boxes: List[Tuple[int, int, int, int]],
        labels: Optional[List[str]] = None,
        confidences: Optional[List[float]] = None,
        color: Tuple[int, int, int] = (0, 255, 0)
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels on image
        
        Args:
            image: Input image
            boxes: List of bounding boxes
            labels: Optional class labels
            confidences: Optional confidence scores
            color: Box color (BGR)
            
        Returns:
            annotated_image: Image with annotations
        """
        annotated = image.copy()
        
        # Convert grayscale to BGR if needed
        if len(annotated.shape) == 2:
            annotated = cv2.cvtColor(annotated, cv2.COLOR_GRAY2BGR)
        
        for idx, (x, y, w, h) in enumerate(boxes):
            # Draw bounding box
            cv2.rectangle(annotated, (x, y), (x + w, y + h), color, 2)
            
            # Prepare label
            if labels and idx < len(labels):
                label_text = labels[idx]
                if confidences and idx < len(confidences):
                    label_text += f" {confidences[idx]:.2f}"
            else:
                label_text = f"Defect {idx + 1}"
            
            # Draw label background
            (text_w, text_h), baseline = cv2.getTextSize(
                label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 2
            )
            
            cv2.rectangle(
                annotated,
                (x, y - text_h - 8),
                (x + text_w + 4, y),
                color,
                -1
            )
            
            # Draw label text
            cv2.putText(
                annotated,
                label_text,
                (x + 2, y - 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 0),
                2
            )
        
        return annotated


# Utility functions for Streamlit integration

def get_available_models(models_dir: Optional[str] = None) -> List[str]:
    """
    Get list of available trained models
    
    Args:
        models_dir: Directory containing model files
        
    Returns:
        List of model filenames
    """
    if models_dir is None:
        models_dir = os.path.join(pcb_detection_root, "output", "models")
    
    if not os.path.exists(models_dir):
        return []
    
    models = []
    for file in os.listdir(models_dir):
        if file.endswith(('.h5', '.keras')):
            models.append(os.path.join(models_dir, file))
    
    return models


def load_model_if_available(model_name: Optional[str] = None) -> Optional[DefectDetector]:
    """
    Load model if available, otherwise return detector without model
    
    Args:
        model_name: Name or path of model to load
        
    Returns:
        DefectDetector instance
    """
    if model_name and model_name != "None (Detection Only)":
        if os.path.exists(model_name):
            return DefectDetector(model_path=model_name)
        else:
            # Try to find in models directory
            models_dir = os.path.join(pcb_detection_root, "output", "models")
            model_path = os.path.join(models_dir, model_name)
            
            if os.path.exists(model_path):
                return DefectDetector(model_path=model_path)
    
    # Return detector without classification
    return DefectDetector()


def process_and_predict(
    template_path: str,
    test_path: str,
    model_name: Optional[str] = None,
    min_area: int = 50
) -> Dict[str, Any]:
    """
    Main entry point for processing from Streamlit UI
    
    Args:
        template_path: Path to template image
        test_path: Path to test image
        model_name: Optional model name for classification
        min_area: Minimum defect area threshold
        
    Returns:
        Processing results dictionary
    """
    # Initialize detector
    detector = DefectDetector(min_area=min_area)
    
    # Load model if specified
    if model_name and model_name != "None (Detection Only)":
        models_dir = os.path.join(pcb_detection_root, "output", "models")
        
        # Check if it's a full path or just filename
        if os.path.exists(model_name):
            detector.load_model(model_name)
        else:
            model_path = os.path.join(models_dir, model_name)
            if os.path.exists(model_path):
                detector.load_model(model_path)
    
    # Process images
    results = detector.process_image_pair(
        template_path,
        test_path,
        classify=(detector.model is not None)
    )
    
    return results


def batch_process_directory(
    templates_dir: str,
    test_dir: str,
    output_dir: str,
    model_path: Optional[str] = None,
    min_area: int = 50
) -> Dict[str, Any]:
    """
    Batch process multiple images
    
    Args:
        templates_dir: Directory containing template images
        test_dir: Directory containing test images
        output_dir: Output directory for results
        model_path: Optional model path
        min_area: Minimum defect area
        
    Returns:
        Summary of batch processing
    """
    from src.utils import get_image_files, find_template
    
    detector = DefectDetector(model_path=model_path, min_area=min_area)
    
    os.makedirs(output_dir, exist_ok=True)
    results_dir = os.path.join(output_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    
    test_images = get_image_files(test_dir)
    
    results_summary = {
        'total_processed': 0,
        'successful': 0,
        'failed': 0,
        'total_defects': 0,
        'results': []
    }
    
    for test_path in test_images:
        try:
            # Parse filename to get template ID
            filename = os.path.basename(test_path)
            template_id, defect_class = parse_filename(filename)
            
            # Find template
            template_path = find_template(template_id, templates_dir)
            
            if not template_path:
                logger.warning(f"Template not found for {filename}")
                results_summary['failed'] += 1
                continue
            
            # Process
            result = detector.process_image_pair(template_path, test_path)
            
            if result['success']:
                results_summary['successful'] += 1
                results_summary['total_defects'] += result['num_defects']
                
                # Save annotated image
                template_img, test_img = load_images(template_path, test_path)
                annotated = detector.annotate_image(
                    test_img,
                    result['boxes'],
                    result['labels'],
                    result['confidences']
                )
                
                output_filename = f"{template_id}_{defect_class}_result.png"
                cv2.imwrite(os.path.join(results_dir, output_filename), annotated)
                
                results_summary['results'].append({
                    'filename': filename,
                    'template_id': template_id,
                    'defect_class': defect_class,
                    'num_defects': result['num_defects'],
                    'labels': result['labels']
                })
            else:
                results_summary['failed'] += 1
            
            results_summary['total_processed'] += 1
            
        except Exception as e:
            logger.error(f"Error processing {test_path}: {e}")
            results_summary['failed'] += 1
            results_summary['total_processed'] += 1
    
    # Save summary
    summary_path = os.path.join(output_dir, "processing_summary.json")
    with open(summary_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    logger.info(f"Batch processing complete: {results_summary['successful']}/{results_summary['total_processed']} successful")
    
    return results_summary


if __name__ == "__main__":
    # Test the backend pipeline
    print("PCB Defect Detection - Backend Inference Pipeline")
    print("=" * 50)
    
    # Check for available models
    models = get_available_models()
    print(f"\nAvailable models: {len(models)}")
    for model in models:
        print(f"  - {os.path.basename(model)}")
    
    # Initialize detector
    detector = DefectDetector()
    print(f"\nDefect detector initialized (Model: {'Yes' if detector.model else 'No'})")
    print(f"Minimum defect area: {detector.min_area} pixels")
    
    print("\n✅ Backend pipeline ready!")
    print("\nTo use the web interface, run:")
    print("  streamlit run app.py")
