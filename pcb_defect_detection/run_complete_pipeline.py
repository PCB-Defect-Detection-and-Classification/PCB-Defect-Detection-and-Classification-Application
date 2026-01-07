#!/usr/bin/env python3
"""
End-to-End PCB Defect Detection & Classification Pipeline
Combines Milestone 1 (Detection) and Milestone 2 (Classification)
"""

import os
import sys
import argparse

def run_milestone1(dataset_path, output_dir):
    """Run Milestone 1: Defect Detection and ROI Extraction"""
    print("\n" + "="*70)
    print("🎯 MILESTONE 1: DEFECT DETECTION & ROI EXTRACTION")
    print("="*70)
    
    cmd = f'python main.py --dataset "{dataset_path}" --output "{output_dir}"'
    print(f"Running: {cmd}")
    
    result = os.system(cmd)
    
    if result == 0:
        print("\n✅ Milestone 1 completed successfully!")
        return True
    else:
        print("\n❌ Milestone 1 failed!")
        return False


def run_milestone2(data_dir, output_dir, epochs_phase1=20, epochs_phase2=40):
    """Run Milestone 2: Deep Learning Classification"""
    print("\n" + "="*70)
    print("🚀 MILESTONE 2: DEEP LEARNING CLASSIFICATION")
    print("="*70)
    
    cmd = f'python train_classifier.py --data "{data_dir}" --output "{output_dir}" --epochs-phase1 {epochs_phase1} --epochs-phase2 {epochs_phase2}'
    print(f"Running: {cmd}")
    
    result = os.system(cmd)
    
    if result == 0:
        print("\n✅ Milestone 2 completed successfully!")
        return True
    else:
        print("\n❌ Milestone 2 failed!")
        return False


def main():
    parser = argparse.ArgumentParser(
        description='Complete PCB Defect Detection & Classification Pipeline',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Full pipeline with default settings
  python run_complete_pipeline.py --dataset /path/to/PCB_DATASET

  # Quick test with fewer epochs
  python run_complete_pipeline.py --dataset /path/to/PCB_DATASET --quick

  # Run only Milestone 1
  python run_complete_pipeline.py --dataset /path/to/PCB_DATASET --milestone1-only

  # Run only Milestone 2 (assuming ROIs already extracted)
  python run_complete_pipeline.py --milestone2-only
        """
    )
    
    parser.add_argument('--dataset', type=str,
                        help='Path to PCB dataset (for Milestone 1)')
    parser.add_argument('--rois', type=str, default='batch_processing_output/rois',
                        help='Path to extracted ROIs (for Milestone 2)')
    parser.add_argument('--output-m1', type=str, default='batch_processing_output',
                        help='Output directory for Milestone 1')
    parser.add_argument('--output-m2', type=str, default='output/models',
                        help='Output directory for Milestone 2')
    parser.add_argument('--milestone1-only', action='store_true',
                        help='Run only Milestone 1')
    parser.add_argument('--milestone2-only', action='store_true',
                        help='Run only Milestone 2')
    parser.add_argument('--quick', action='store_true',
                        help='Quick test mode (fewer epochs)')
    parser.add_argument('--epochs-phase1', type=int, default=20,
                        help='Phase 1 training epochs (ignored in quick mode)')
    parser.add_argument('--epochs-phase2', type=int, default=40,
                        help='Phase 2 training epochs (ignored in quick mode)')
    
    args = parser.parse_args()
    
    # Quick mode settings
    if args.quick:
        epochs_phase1 = 5
        epochs_phase2 = 10
        print("\n⚡ QUICK TEST MODE: Using fewer epochs (5 + 10)")
    else:
        epochs_phase1 = args.epochs_phase1
        epochs_phase2 = args.epochs_phase2
    
    print("="*70)
    print("🎯 COMPLETE PCB DEFECT DETECTION & CLASSIFICATION PIPELINE")
    print("="*70)
    print("\n📋 Configuration:")
    
    # Run pipeline
    success = True
    
    if not args.milestone2_only:
        # Milestone 1
        if not args.dataset:
            print("❌ Error: --dataset required for Milestone 1")
            return
        
        print(f"   Dataset: {args.dataset}")
        print(f"   M1 Output: {args.output_m1}")
        
        success = run_milestone1(args.dataset, args.output_m1)
        
        if not success:
            print("\n❌ Pipeline stopped due to Milestone 1 failure")
            return
    
    if not args.milestone1_only and success:
        # Milestone 2
        roi_dir = os.path.join(args.output_m1, 'rois') if not args.milestone2_only else args.rois
        
        if not os.path.exists(roi_dir):
            print(f"\n❌ Error: ROI directory not found: {roi_dir}")
            print("💡 Please run Milestone 1 first to extract ROIs")
            return
        
        print(f"   ROIs: {roi_dir}")
        print(f"   M2 Output: {args.output_m2}")
        print(f"   Training: Phase 1 ({epochs_phase1} epochs) + Phase 2 ({epochs_phase2} epochs)")
        
        success = run_milestone2(roi_dir, args.output_m2, epochs_phase1, epochs_phase2)
    
    # Final summary
    print("\n" + "="*70)
    if success:
        print("🎉 COMPLETE PIPELINE FINISHED SUCCESSFULLY!")
        print("="*70)
        
        if not args.milestone2_only:
            print(f"\n📁 Milestone 1 Outputs:")
            print(f"   ROIs: {os.path.join(args.output_m1, 'rois')}/")
            print(f"   Results: {os.path.join(args.output_m1, 'results')}/")
        
        if not args.milestone1_only:
            print(f"\n📁 Milestone 2 Outputs:")
            print(f"   Models: {args.output_m2}/")
            print(f"   Confusion Matrix: {args.output_m2}/confusion_matrix_final.png")
            print(f"   Training History: {args.output_m2}/training_history_final.png")
        
        print("\n💡 Next Steps:")
        print("   • Check confusion matrix for per-class performance")
        print("   • Use predict.py for inference on new images")
        print("   • Review training history plots")
    else:
        print("❌ PIPELINE FAILED!")
        print("="*70)
    
    print("="*70)


if __name__ == "__main__":
    main()
