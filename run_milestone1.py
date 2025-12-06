"""
Quick run script for Milestone 1
This script provides an easy way to run the complete Milestone 1 pipeline.
"""

import sys
from pathlib import Path
from milestone1_image_processing import PCBDefectProcessor, find_image_pairs
from dataset_inspector import inspect_dataset
import json

def main():
    """Run complete Milestone 1 pipeline."""
    
    print("\n" + "="*70)
    print("MILESTONE 1: DATASET PREPARATION AND IMAGE PROCESSING")
    print("="*70)
    
    dataset_path = "pcb-defect-dataset"
    
    # Step 1: Dataset Inspection
    print("\n[1/3] Running Dataset Inspection...")
    print("-" * 70)
    try:
        stats = inspect_dataset(dataset_path)
        print("✓ Dataset inspection completed")
    except Exception as e:
        print(f"✗ Error during inspection: {e}")
        return
    
    # Step 2: Initialize Processor
    print("\n[2/3] Initializing Image Processor...")
    print("-" * 70)
    try:
        processor = PCBDefectProcessor(dataset_path)
        print("✓ Processor initialized")
        print(f"  Output directory: {processor.output_dir}")
    except Exception as e:
        print(f"✗ Error initializing processor: {e}")
        return
    
    # Step 3: Process Image Pairs
    print("\n[3/3] Processing Image Pairs...")
    print("-" * 70)
    
    # Find image pairs
    pairs = find_image_pairs(Path(dataset_path), split='train')
    
    if not pairs:
        print("  No pairs found in train set, trying test set...")
        pairs = find_image_pairs(Path(dataset_path), split='test')
    
    if not pairs:
        print("  No pairs found in test set, trying val set...")
        pairs = find_image_pairs(Path(dataset_path), split='val')
    
    if not pairs:
        print("✗ No image pairs found. Cannot proceed with processing.")
        print("\nNote: The script looks for images with similar base names.")
        print("      If your dataset has a different structure, you may need")
        print("      to modify the pair-finding logic.")
        return
    
    print(f"  Found {len(pairs)} image pairs")
    
    # Process first 5 pairs (or all if less than 5)
    num_samples = min(5, len(pairs))
    print(f"  Processing first {num_samples} pairs...")
    
    all_results = []
    successful = 0
    
    for i, (template_path, test_path) in enumerate(pairs[:num_samples]):
        template_name = Path(template_path).stem
        test_name = Path(test_path).stem
        output_name = f"sample_{i+1:02d}"
        
        print(f"\n  Processing pair {i+1}/{num_samples}: {output_name}")
        
        try:
            results = processor.process_image_pair(
                template_path, test_path, output_name
            )
            all_results.append(results)
            successful += 1
            print(f"    ✓ Success - Found {results['num_contours']} defect regions")
        except Exception as e:
            print(f"    ✗ Error: {str(e)}")
            continue
    
    # Save results
    if all_results:
        results_file = processor.output_dir / "processing_results.json"
        with open(results_file, 'w') as f:
            json.dump(all_results, f, indent=2)
        
        print("\n" + "="*70)
        print("MILESTONE 1 COMPLETED SUCCESSFULLY")
        print("="*70)
        print(f"\n✓ Processed {successful}/{num_samples} image pairs successfully")
        print(f"✓ Output directory: {processor.output_dir}")
        print(f"✓ Results saved to: {results_file}")
        
        # Print summary statistics
        if all_results:
            avg_contours = sum(r['num_contours'] for r in all_results) / len(all_results)
            avg_defect_pct = sum(r['defect_percentage'] for r in all_results) / len(all_results)
            
            print(f"\nSummary Statistics:")
            print(f"  Average contours per image: {avg_contours:.2f}")
            print(f"  Average defect percentage: {avg_defect_pct:.2f}%")
        
        print("\nGenerated Outputs:")
        print("  - Aligned images: milestone1_outputs/aligned_images/")
        print("  - Subtraction maps: milestone1_outputs/subtraction_maps/")
        print("  - Thresholded images: milestone1_outputs/thresholded/")
        print("  - Filtered images: milestone1_outputs/filtered/")
        print("  - Contour visualizations: milestone1_outputs/contours/")
        print("  - Defect masks: milestone1_outputs/defect_masks/")
        print("  - Complete visualizations: milestone1_outputs/visualizations/")
    else:
        print("\n✗ No pairs were processed successfully. Please check the error messages above.")

if __name__ == "__main__":
    main()

