"""
Milestone 2: Two-Phase Training Pipeline
Implements professional transfer learning strategy for 95%+ accuracy
"""

import tensorflow as tf
from tensorflow.keras import optimizers
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns


def train_phase1(model, train_ds, val_ds, epochs=30, learning_rate=5e-4, label_smoothing=0.1, callbacks=None):
    """
    Phase 1: Train classification head with frozen backbone
    
    Args:
        model: Compiled Keras model
        train_ds: Training dataset
        val_ds: Validation dataset
        epochs: Number of training epochs
        learning_rate: Learning rate for Adam optimizer
        callbacks: List of Keras callbacks
    
    Returns:
        Training history
    """
    
    print("🚀 PHASE 1: Classification Head Training")
    print("=" * 50)
    
    # Compile model with label smoothing
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"]
    )
    
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"✅ Model compiled for Phase 1")
    print(f"   Optimizer: Adam (lr={learning_rate})")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    print(f"\n🎯 Starting Phase 1 training ({epochs} epochs)...")
    
    history = model.fit(
        train_ds,
        epochs=epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1
    )
    
    best_val_acc = max(history.history['val_accuracy'])
    epochs_trained = len(history.history['loss'])
    
    print(f"\n✅ PHASE 1 COMPLETED!")
    print(f"   Epochs trained: {epochs_trained}")
    print(f"   Best validation accuracy: {best_val_acc*100:.2f}%")
    
    return history


def train_phase2(model, base_model, train_ds, val_ds, history_phase1, 
                 epochs=60, learning_rate=5e-6, unfreeze_layers=50, label_smoothing=0.1, callbacks=None):
    """
    Phase 2: Fine-tune with partially unfrozen backbone
    
    Args:
        model: Model from Phase 1
        base_model: Base EfficientNetV2B2 model
        train_ds: Training dataset
        val_ds: Validation dataset
        history_phase1: Training history from Phase 1
        epochs: Number of training epochs
        learning_rate: Learning rate (much lower than Phase 1)
        unfreeze_layers: Number of layers to unfreeze
        callbacks: List of Keras callbacks
    
    Returns:
        Training history
    """
    
    print("\n🔥 PHASE 2: Fine-Tuning with Unfrozen Layers")
    print("=" * 52)
    
    # Unfreeze base model strategically
    from .classifier import unfreeze_base_model
    unfreeze_base_model(base_model, unfreeze_layers)
    
    # Recompile with lower learning rate and label smoothing
    model.compile(
        optimizer=optimizers.Adam(learning_rate=learning_rate),
        loss=tf.keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing),
        metrics=["accuracy"]
    )
    
    trainable_params = sum([tf.keras.backend.count_params(w) for w in model.trainable_weights])
    print(f"✅ Model recompiled for Phase 2")
    print(f"   Optimizer: Adam (lr={learning_rate})")
    print(f"   Trainable parameters: {trainable_params:,}")
    
    print(f"\n🎯 Starting Phase 2 fine-tuning ({epochs} epochs)...")
    
    history = model.fit(
        train_ds,
        epochs=epochs,
        initial_epoch=len(history_phase1.history['loss']),
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1
    )
    
    best_val_acc = max(history.history['val_accuracy'])
    epochs_trained = len(history.history['loss'])
    
    print(f"\n✅ PHASE 2 COMPLETED!")
    print(f"   Epochs trained: {epochs_trained}")
    print(f"   Best validation accuracy: {best_val_acc*100:.2f}%")
    
    return history


def combine_histories(history_phase1, history_phase2):
    """
    Combine training histories from both phases
    
    Args:
        history_phase1: History from Phase 1
        history_phase2: History from Phase 2
    
    Returns:
        Combined history dictionary
    """
    
    combined = {
        'accuracy': history_phase1.history['accuracy'] + history_phase2.history['accuracy'],
        'val_accuracy': history_phase1.history['val_accuracy'] + history_phase2.history['val_accuracy'],
        'loss': history_phase1.history['loss'] + history_phase2.history['loss'],
        'val_loss': history_phase1.history['val_loss'] + history_phase2.history['val_loss']
    }
    
    return combined


def evaluate_model(model, test_ds, class_names, output_dir="output"):
    """
    Comprehensive model evaluation with metrics and visualizations
    
    Args:
        model: Trained Keras model
        test_ds: Test dataset
        class_names: List of class names
        output_dir: Directory to save results
    
    Returns:
        Test accuracy
    """
    
    print("\n📊 COMPREHENSIVE MODEL EVALUATION")
    print("=" * 40)
    
    # Evaluate on test set
    print("🎯 Evaluating on test set...")
    test_loss, test_accuracy = model.evaluate(test_ds, verbose=0)
    
    print(f"\n🎯 FINAL TEST RESULTS:")
    print(f"   Test Loss: {test_loss:.4f}")
    print(f"   Test Accuracy: {test_accuracy*100:.2f}%")
    
    # Generate predictions
    print("\n🔍 Generating detailed predictions...")
    y_true = []
    y_pred = []
    
    for images, labels in test_ds:
        predictions = model.predict(images, verbose=0)
        y_true.extend(labels.numpy())
        y_pred.extend(np.argmax(predictions, axis=1))
    
    # Classification report
    print("\n📋 DETAILED CLASSIFICATION REPORT:")
    print("=" * 50)
    print(classification_report(y_true, y_pred, target_names=class_names, digits=4))
    
    # Confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    plt.figure(figsize=(12, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_names, yticklabels=class_names,
                cbar_kws={'label': 'Count'})
    plt.title('Confusion Matrix - PCB Defect Classification', fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'confusion_matrix_final.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Confusion matrix saved to {output_dir}/confusion_matrix_final.png")
    
    # Final status
    target_achieved = test_accuracy >= 0.95
    
    print("\n" + "="*60)
    print("🎯 MILESTONE 2 FINAL STATUS")
    print("="*60)
    print(f"🎯 Target: ≥95% Classification Accuracy")
    print(f"📊 Achieved: {test_accuracy*100:.2f}%")
    print(f"🏆 Result: {'✅ MILESTONE 2 COMPLETED!' if target_achieved else '⚠️ Target not reached'}")
    print("="*60)
    
    return test_accuracy


def plot_training_history(history_phase1, history_phase2=None, output_dir="output"):
    """
    Plot training history from both phases
    
    Args:
        history_phase1: History from Phase 1
        history_phase2: History from Phase 2 (optional)
        output_dir: Directory to save plots
    """
    
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    if history_phase2:
        combined = combine_histories(history_phase1, history_phase2)
        phase1_end = len(history_phase1.history['accuracy'])
    else:
        combined = {
            'accuracy': history_phase1.history['accuracy'],
            'val_accuracy': history_phase1.history['val_accuracy'],
            'loss': history_phase1.history['loss'],
            'val_loss': history_phase1.history['val_loss']
        }
        phase1_end = len(combined['accuracy'])
    
    epochs = range(1, len(combined['accuracy']) + 1)
    
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # Accuracy plot
    axes[0].plot(epochs, [a*100 for a in combined['accuracy']], 'b-', label='Training', linewidth=2)
    axes[0].plot(epochs, [a*100 for a in combined['val_accuracy']], 'r-', label='Validation', linewidth=2)
    if history_phase2:
        axes[0].axvline(x=phase1_end, color='green', linestyle='--', label='Start Fine-Tuning', alpha=0.7)
    axes[0].axhline(y=95, color='orange', linestyle=':', label='Target (95%)', alpha=0.8)
    axes[0].set_title('Training Progress - Accuracy', fontweight='bold', fontsize=14)
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Accuracy (%)')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Loss plot
    axes[1].plot(epochs, combined['loss'], 'b-', label='Training', linewidth=2)
    axes[1].plot(epochs, combined['val_loss'], 'r-', label='Validation', linewidth=2)
    if history_phase2:
        axes[1].axvline(x=phase1_end, color='green', linestyle='--', label='Start Fine-Tuning', alpha=0.7)
    axes[1].set_title('Training Progress - Loss', fontweight='bold', fontsize=14)
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Loss')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'training_history_final.png'), dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"✅ Training history plot saved to {output_dir}/training_history_final.png")
