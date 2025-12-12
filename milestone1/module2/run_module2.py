"""
Run Module 2: Contour Detection and ROI Extraction
This script processes Module 1 outputs to extract defect ROIs.
"""

from pathlib import Path
import cv2
import numpy as np
from module2_roi_extraction import ROIExtractor, process_image_for_roi_extraction, evaluate_roi_precision
from milestone1_image_processing import PCBDefectProcessor, find_image_pairs
import json

def main():
    """Run Module 2 ROI extraction pipeline."""
    
    print("=" * 70)
    print("MODULE 2: CONTOUR DETECTION AND ROI EXTRACTION")
    print("=" * 70)
    
    # Initialize ROI extractor
    extractor = ROIExtractor(output_dir="module2_outputs")
    
    # Initialize Module 1 processor to get binary images
    dataset_path = "PCB-master/PCB_DATASET"
    processor = PCBDefectProcessor(dataset_path, enable_alignment=True)
    
    # Find image pairs
    print("\n[1/4] Finding Image Pairs...")
    print("-" * 70)
    pairs = find_image_pairs(dataset_path)
    
    if not pairs:
        print("✗ No image pairs found!")
        return
    
    print(f"✓ Found {len(pairs)} image pairs")
    
    # Process samples
    print("\n[2/4] Processing Images for ROI Extraction...")
    print("-" * 70)
    
    num_samples = min(10, len(pairs))
    all_results = []
    
    for i, (template_path, test_path) in enumerate(pairs[:num_samples]):
        print(f"\nProcessing pair {i+1}/{num_samples}...")
        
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
            image_name = f"sample_{i+1:02d}"
            result = process_image_for_roi_extraction(
                original_image=aligned_test,
                binary_image=filtered,
                image_name=image_name,
                extractor=extractor,
                defect_label=defect_label
            )
            
            all_results.append(result)
            print(f"  ✓ Extracted {result['num_rois']} ROIs")
            
        except Exception as e:
            print(f"  ✗ Error: {str(e)}")
            import traceback
            traceback.print_exc()
            continue
    
    # Save results
    print("\n[3/4] Saving Results...")
    print("-" * 70)
    
    results_file = extractor.output_dir / "roi_extraction_results.json"
    with open(results_file, 'w') as f:
        json.dump(all_results, f, indent=2)
    
    print(f"✓ Results saved to: {results_file}")
    
    # Create labeled dataset
    print("\n[4/4] Creating Labeled Dataset...")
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

