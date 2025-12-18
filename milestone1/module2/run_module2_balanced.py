"""
Run Module 2: Contour Detection and ROI Extraction (Balanced Version)
This script processes Module 1 outputs to extract defect ROIs from ALL defect types.
"""

from pathlib import Path
import cv2
import numpy as np
import sys
import os

# Add parent directories to path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '../module1')))
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from module2_roi_extraction import ROIExtractor, process_image_for_roi_extraction, evaluate_roi_precision
from milestone1_image_processing import PCBDefectProcessor, find_image_pairs
import json
from collections import defaultdict
import random

def get_balanced_pairs(pairs, samples_per_class=5):
    """
    Get balanced samples from each defect type.
    
    Args:
        pairs: List of (template_path, test_path) tuples
        samples_per_class: Number of samples to take from each defect type
        
    Returns:
        Balanced list of pairs
    """
    # Group pairs by defect type
    defect_groups = defaultdict(list)
    
    for template_path, test_path in pairs:
        # Extract defect type from path
        path_str = str(test_path).lower()
        defect_type = None
        
        defect_types_map = {
            'missing_hole': 'missing_hole',
            'mouse_bite': 'mouse_bite',
            'open_circuit': 'open_circuit',
            'short': 'short',
            'spur': 'spur',
            'spurious_copper': 'spurious_copper'
        }
        
        for key, label in defect_types_map.items():
            if key in path_str:
                defect_type = label
                break
        
        if defect_type:
            defect_groups[defect_type].append((template_path, test_path))
    
    # Sample from each group
    balanced_pairs = []
    random.seed(42)  # For reproducibility
    
    print(f"\nDefect type distribution:")
    for defect_type, group_pairs in sorted(defect_groups.items()):
        print(f"  {defect_type}: {len(group_pairs)} pairs available")
        # Sample randomly from this group
        sample_size = min(samples_per_class, len(group_pairs))
        sampled = random.sample(group_pairs, sample_size)
        balanced_pairs.extend(sampled)
        print(f"    -> Selected {sample_size} pairs")
    
    # Shuffle the final list
    random.shuffle(balanced_pairs)
    
    return balanced_pairs

def main():
    """Run Module 2 ROI extraction pipeline with balanced sampling."""
    
    print("=" * 70)
    print("MODULE 2: CONTOUR DETECTION AND ROI EXTRACTION (BALANCED)")
    print("=" * 70)
    
    # Initialize ROI extractor
    extractor = ROIExtractor(output_dir="module2_outputs")
    
    # Initialize Module 1 processor to get binary images
    # Get path relative to project root
    BASE_DIR = Path(__file__).parent.parent.parent
    dataset_path = str(BASE_DIR / "PCB-master" / "PCB_DATASET")
    processor = PCBDefectProcessor(dataset_path, enable_alignment=True)
    
    # Find image pairs
    print("\n[1/4] Finding Image Pairs...")
    print("-" * 70)
    all_pairs = find_image_pairs(dataset_path)
    
    if not all_pairs:
        print("✗ No image pairs found!")
        return
    
    print(f"✓ Found {len(all_pairs)} total image pairs")
    
    # Get balanced pairs (5 samples per defect type = 30 total)
    print("\n[2/4] Selecting Balanced Samples...")
    print("-" * 70)
    balanced_pairs = get_balanced_pairs(all_pairs, samples_per_class=5)
    print(f"✓ Selected {len(balanced_pairs)} balanced pairs")
    
    # Process samples
    print("\n[3/4] Processing Images for ROI Extraction...")
    print("-" * 70)
    
    all_results = []
    
    for i, (template_path, test_path) in enumerate(balanced_pairs):
        print(f"\nProcessing pair {i+1}/{len(balanced_pairs)}...")
        
        try:
            # Load and preprocess images
            template, test = processor.preprocess_image_pair(template_path, test_path)
            
            # Align images if needed
            if processor.enable_alignment:
                aligned_test, _ = processor.align_images(template, test)
            else:
                aligned_test = test.copy()
                if aligned_test.shape[:2] != template.shape[:2]:
                    aligned_test = cv2.resize(aligned_test, (template.shape[1], template.shape[0]))
            
            # Get binary image using Module 1 pipeline
            diff_map = processor.image_subtraction(template, aligned_test)
            binary, _ = processor.otsu_thresholding(diff_map)
            filtered = processor.morphological_filters(binary)
            
            # Extract defect label from path
            defect_label = extractor.get_defect_label(test_path)
            
            # Extract ROIs
            image_name = f"balanced_{i+1:03d}"
            result = process_image_for_roi_extraction(
                original_image=aligned_test,
                binary_image=filtered,
                image_name=image_name,
                extractor=extractor,
                defect_label=defect_label
            )
            
            all_results.append(result)
            print(f"  ✓ Extracted {result['num_rois']} ROIs (label: {defect_label})")
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save results
    print("\n[4/4] Saving Results...")
    print("-" * 70)
    
    results_file = extractor.output_dir / "roi_extraction_results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"✓ Results saved to: {results_file}")
    
    # Create labeled dataset
    print("\n[5/5] Creating Labeled Dataset...")
    print("-" * 70)
    
    dataset_info = extractor.create_labeled_sample_dataset(all_results)
    
    # Evaluate ROI precision
    print("\n" + "=" * 70)
    print("EVALUATION METRICS")
    print("=" * 70)
    
    metrics = evaluate_roi_precision(all_results)
    
    print(f"\nTotal Images Processed: {metrics['total_images_processed']}")
    print(f"Total ROIs Extracted: {metrics['total_rois_extracted']}")
    print(f"Average ROIs per Image: {metrics['average_rois_per_image']:.2f}")
    print(f"Average ROI Area: {metrics['average_roi_area']:.2f} pixels")
    print(f"Median ROI Area: {metrics['median_roi_area']:.2f} pixels")
    print(f"Average Aspect Ratio: {metrics['average_aspect_ratio']:.2f}")
    print(f"ROI Area Std Dev: {metrics['roi_area_std']:.2f}")
    
    # Save metrics
    metrics_file = extractor.output_dir / "evaluation_metrics.json"
    with open(metrics_file, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    print(f"\n✓ Metrics saved to: {metrics_file}")
    
    print("\n" + "=" * 70)
    print("MODULE 2 COMPLETED SUCCESSFULLY")
    print("=" * 70)
    print(f"\nOutput Directory: {extractor.output_dir}")
    print("\nGenerated Outputs:")
    print("  - Cropped ROIs: module2_outputs/cropped_rois/")
    print("  - Contour Visualizations: module2_outputs/contour_visualizations/")
    print("  - Annotations: module2_outputs/annotations/")
    print("  - Labeled Samples: module2_outputs/labeled_samples/")
    print("  - Evaluation Metrics: module2_outputs/evaluation_metrics.json")

if __name__ == "__main__":
    main()

