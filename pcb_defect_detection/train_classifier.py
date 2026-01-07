"""
Milestone 2: Training Script for PCB Defect Classification
Run this after Milestone 1 ROI extraction is complete
"""

import os
import sys
import argparse
import tensorflow as tf

# Add src to path
sys.path.append('src')

from src.classifier import (
    build_efficientnet_classifier,
    load_dataset,
    get_callbacks
)
from src.training import (
    train_phase1,
    train_phase2,
    evaluate_model,
    plot_training_history
)


def main():
    parser = argparse.ArgumentParser(description='Train PCB Defect Classifier')
    parser.add_argument('--data', type=str, default='batch_processing_output/rois',
                        help='Path to ROI dataset directory')
    parser.add_argument('--output', type=str, default='output/models',
                        help='Output directory for models')
    parser.add_argument('--img-size', type=int, default=260,
                        help='Image size (square)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size for training')
    parser.add_argument('--epochs-phase1', type=int, default=20,
                        help='Number of epochs for Phase 1')
    parser.add_argument('--epochs-phase2', type=int, default=40,
                        help='Number of epochs for Phase 2')
    parser.add_argument('--lr-phase1', type=float, default=1e-3,
                        help='Learning rate for Phase 1')
    parser.add_argument('--lr-phase2', type=float, default=1e-5,
                        help='Learning rate for Phase 2')
    parser.add_argument('--unfreeze-layers', type=int, default=50,
                        help='Number of layers to unfreeze in Phase 2')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed for reproducibility')
    parser.add_argument('--skip-phase2', action='store_true',
                        help='Skip Phase 2 (only train head)')
    
    args = parser.parse_args()
    
    # Check if data directory exists
    if not os.path.exists(args.data):
        print(f"❌ Error: Data directory not found: {args.data}")
        print("\n💡 Please run Milestone 1 first to extract ROIs:")
        print("   python main.py --dataset /path/to/PCB_DATASET --output batch_processing_output")
        return
    
    # Set random seeds
    tf.random.set_seed(args.seed)
    
    print("="*70)
    print("🎯 MILESTONE 2: PCB DEFECT CLASSIFICATION TRAINING")
    print("="*70)
    
    # Configuration
    img_size = (args.img_size, args.img_size)
    print(f"\n📋 Configuration:")
    print(f"   Data directory: {args.data}")
    print(f"   Output directory: {args.output}")
    print(f"   Image size: {img_size}")
    print(f"   Batch size: {args.batch_size}")
    print(f"   Phase 1 epochs: {args.epochs_phase1}")
    print(f"   Phase 2 epochs: {args.epochs_phase2}")
    print(f"   Random seed: {args.seed}")
    
    # Load dataset
    print(f"\n{'='*70}")
    print("📊 STEP 1: LOADING DATASET")
    print("="*70)
    
    train_ds, val_ds, test_ds, class_names = load_dataset(
        args.data,
        img_size=img_size,
        batch_size=args.batch_size,
        seed=args.seed
    )
    
    num_classes = len(class_names)
    print(f"\n✅ Dataset ready:")
    print(f"   Classes ({num_classes}): {', '.join(class_names)}")
    
    # Build model
    print(f"\n{'='*70}")
    print("🏗️ STEP 2: BUILDING MODEL")
    print("="*70)
    
    model, base_model = build_efficientnet_classifier(
        num_classes=num_classes,
        img_size=img_size,
        include_augmentation=True
    )
    
    # Phase 1 Training
    print(f"\n{'='*70}")
    print("🚀 STEP 3: PHASE 1 TRAINING (HEAD ONLY)")
    print("="*70)
    
    callbacks_phase1 = get_callbacks(phase=1, output_dir=args.output)
    
    history_phase1 = train_phase1(
        model=model,
        train_ds=train_ds,
        val_ds=val_ds,
        epochs=args.epochs_phase1,
        learning_rate=args.lr_phase1,
        callbacks=callbacks_phase1
    )
    
    # Phase 2 Training (optional)
    history_phase2 = None
    
    if not args.skip_phase2:
        print(f"\n{'='*70}")
        print("🔥 STEP 4: PHASE 2 TRAINING (FINE-TUNING)")
        print("="*70)
        
        # Load best Phase 1 model
        model_path = os.path.join(args.output, 'best_phase1_model.keras')
        if os.path.exists(model_path):
            print(f"📂 Loading best Phase 1 model from: {model_path}")
            model = tf.keras.models.load_model(model_path)
        
        callbacks_phase2 = get_callbacks(phase=2, output_dir=args.output)
        
        history_phase2 = train_phase2(
            model=model,
            base_model=base_model,
            train_ds=train_ds,
            val_ds=val_ds,
            history_phase1=history_phase1,
            epochs=args.epochs_phase2,
            learning_rate=args.lr_phase2,
            unfreeze_layers=args.unfreeze_layers,
            callbacks=callbacks_phase2
        )
        
        # Load best final model
        final_model_path = os.path.join(args.output, 'best_pcb_classifier_final.keras')
        if os.path.exists(final_model_path):
            print(f"\n📂 Loading best final model from: {final_model_path}")
            model = tf.keras.models.load_model(final_model_path)
    else:
        print("\n⚠️  Phase 2 skipped - using Phase 1 model only")
    
    # Evaluation
    print(f"\n{'='*70}")
    print("📊 STEP 5: FINAL EVALUATION")
    print("="*70)
    
    test_accuracy = evaluate_model(
        model=model,
        test_ds=test_ds,
        class_names=class_names,
        output_dir=args.output
    )
    
    # Plot training history
    print(f"\n📈 Generating training history plots...")
    plot_training_history(
        history_phase1=history_phase1,
        history_phase2=history_phase2,
        output_dir=args.output
    )
    
    # Final summary
    print(f"\n{'='*70}")
    print("🎉 TRAINING COMPLETE!")
    print("="*70)
    print(f"📊 Final Test Accuracy: {test_accuracy*100:.2f}%")
    print(f"📁 Models saved to: {args.output}/")
    
    if history_phase2:
        print(f"   • best_phase1_model.keras")
        print(f"   • best_pcb_classifier_final.keras (BEST)")
    else:
        print(f"   • best_phase1_model.keras (BEST)")
    
    print(f"\n💡 Next steps:")
    print(f"   1. Check confusion matrix: {args.output}/confusion_matrix_final.png")
    print(f"   2. Check training history: {args.output}/training_history_final.png")
    print(f"   3. Use predict.py for inference on new images")
    print("="*70)


if __name__ == "__main__":
    main()
