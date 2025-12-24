"""
Milestone 2: Inference Script for PCB Defect Classification
Use trained model to classify new defect ROIs
"""

import os
import sys
import argparse
import numpy as np
import cv2
import tensorflow as tf
from pathlib import Path

# Add src to path
sys.path.append('src')


def load_model(model_path):
    """Load trained Keras model"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"📂 Loading model from: {model_path}")
    model = tf.keras.models.load_model(model_path)
    print(f"✅ Model loaded successfully")
    
    return model


def preprocess_image(image_path, img_size=(260, 260)):
    """
    Load and preprocess image for prediction
    
    Args:
        image_path: Path to image file
        img_size: Target size (height, width)
    
    Returns:
        Preprocessed image array
    """
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not load image: {image_path}")
    
    # Convert BGR to RGB
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Resize
    img = cv2.resize(img, img_size)
    
    # Normalize to [0, 1]
    img = img.astype(np.float32) / 255.0
    
    # Add batch dimension
    img = np.expand_dims(img, axis=0)
    
    return img


def predict_single(model, image_path, class_names, img_size=(260, 260), top_k=3):
    """
    Predict class for single image
    
    Args:
        model: Trained Keras model
        image_path: Path to image file
        class_names: List of class names
        img_size: Input size for model
        top_k: Number of top predictions to show
    
    Returns:
        Predicted class, confidence, top predictions
    """
    # Preprocess
    img = preprocess_image(image_path, img_size)
    
    # Predict
    predictions = model.predict(img, verbose=0)[0]
    
    # Get top-k predictions
    top_indices = np.argsort(predictions)[::-1][:top_k]
    top_classes = [class_names[i] for i in top_indices]
    top_probs = [predictions[i] for i in top_indices]
    
    # Best prediction
    predicted_class = class_names[np.argmax(predictions)]
    confidence = np.max(predictions)
    
    return predicted_class, confidence, list(zip(top_classes, top_probs))


def predict_batch(model, folder_path, class_names, img_size=(260, 260)):
    """
    Predict classes for all images in folder
    
    Args:
        model: Trained Keras model
        folder_path: Path to folder containing images
        class_names: List of class names
        img_size: Input size for model
    
    Returns:
        List of (filename, predicted_class, confidence)
    """
    results = []
    
    # Get all image files
    extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.JPG', '.PNG']
    image_files = []
    for ext in extensions:
        image_files.extend(Path(folder_path).glob(f'*{ext}'))
    
    if not image_files:
        print(f"⚠️  No image files found in: {folder_path}")
        return results
    
    print(f"📊 Processing {len(image_files)} images...")
    
    for img_path in image_files:
        try:
            predicted_class, confidence, _ = predict_single(
                model, str(img_path), class_names, img_size, top_k=1
            )
            
            results.append({
                'filename': img_path.name,
                'predicted_class': predicted_class,
                'confidence': confidence
            })
            
        except Exception as e:
            print(f"❌ Error processing {img_path.name}: {e}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='PCB Defect Classification Inference')
    parser.add_argument('--model', type=str, required=True,
                        help='Path to trained model (.keras file)')
    parser.add_argument('--image', type=str,
                        help='Path to single image for prediction')
    parser.add_argument('--folder', type=str,
                        help='Path to folder containing multiple images')
    parser.add_argument('--classes', type=str,
                        default='Missing_hole,Mouse_bite,Open_circuit,Short,Spur,Spurious_copper',
                        help='Comma-separated list of class names (in training order)')
    parser.add_argument('--img-size', type=int, default=260,
                        help='Image size (square)')
    parser.add_argument('--top-k', type=int, default=3,
                        help='Number of top predictions to show')
    parser.add_argument('--output', type=str,
                        help='Output CSV file for batch predictions')
    
    args = parser.parse_args()
    
    # Parse class names
    class_names = [c.strip() for c in args.classes.split(',')]
    img_size = (args.img_size, args.img_size)
    
    print("="*70)
    print("🎯 PCB DEFECT CLASSIFICATION - INFERENCE")
    print("="*70)
    
    # Load model
    model = load_model(args.model)
    
    print(f"\n📋 Configuration:")
    print(f"   Model: {args.model}")
    print(f"   Classes ({len(class_names)}): {', '.join(class_names)}")
    print(f"   Image size: {img_size}")
    
    # Single image prediction
    if args.image:
        print(f"\n{'='*70}")
        print("🔍 SINGLE IMAGE PREDICTION")
        print("="*70)
        
        if not os.path.exists(args.image):
            print(f"❌ Error: Image not found: {args.image}")
            return
        
        print(f"📷 Processing: {args.image}")
        
        predicted_class, confidence, top_predictions = predict_single(
            model, args.image, class_names, img_size, args.top_k
        )
        
        print(f"\n✅ PREDICTION RESULT:")
        print(f"   Predicted Class: {predicted_class}")
        print(f"   Confidence: {confidence*100:.2f}%")
        
        print(f"\n📊 Top-{args.top_k} Predictions:")
        for i, (cls, prob) in enumerate(top_predictions, 1):
            print(f"   {i}. {cls:20s}: {prob*100:5.2f}%")
    
    # Batch prediction
    elif args.folder:
        print(f"\n{'='*70}")
        print("📁 BATCH PREDICTION")
        print("="*70)
        
        if not os.path.exists(args.folder):
            print(f"❌ Error: Folder not found: {args.folder}")
            return
        
        print(f"📂 Processing folder: {args.folder}")
        
        results = predict_batch(model, args.folder, class_names, img_size)
        
        if results:
            print(f"\n✅ BATCH RESULTS ({len(results)} images):")
            print(f"{'Filename':<40} {'Predicted Class':<20} {'Confidence':>10}")
            print("-" * 72)
            
            for result in results:
                print(f"{result['filename']:<40} {result['predicted_class']:<20} {result['confidence']*100:>9.2f}%")
            
            # Save to CSV if requested
            if args.output:
                import csv
                with open(args.output, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=['filename', 'predicted_class', 'confidence'])
                    writer.writeheader()
                    writer.writerows(results)
                
                print(f"\n💾 Results saved to: {args.output}")
            
            # Summary statistics
            class_counts = {}
            for result in results:
                cls = result['predicted_class']
                class_counts[cls] = class_counts.get(cls, 0) + 1
            
            print(f"\n📊 CLASS DISTRIBUTION:")
            for cls, count in sorted(class_counts.items()):
                percentage = (count / len(results)) * 100
                print(f"   {cls:20s}: {count:3d} ({percentage:5.1f}%)")
        else:
            print("❌ No images processed")
    
    else:
        print("\n❌ Error: Please specify either --image or --folder")
        print("\n💡 Usage:")
        print("   Single image:  python predict.py --model model.keras --image defect.png")
        print("   Batch predict: python predict.py --model model.keras --folder test_images/")
    
    print("\n" + "="*70)


if __name__ == "__main__":
    main()
