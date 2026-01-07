"""
Milestone 2: Deep Learning Classifier for PCB Defect Classification
Uses EfficientNetV2B2 architecture for 95%+ accuracy
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models, optimizers, regularizers
import numpy as np
import os


def build_efficientnet_classifier(num_classes, img_size=(260, 260), include_augmentation=True, dropout_rate=0.4):
    """
    Build EfficientNetV2B2 model for PCB defect classification
    
    Args:
        num_classes: Number of defect classes
        img_size: Input image size (height, width)
        include_augmentation: Whether to include data augmentation
    
    Returns:
        model: Compiled Keras model
        base_model: Base EfficientNetV2B2 model (for fine-tuning)
    """
    
    print(f"🏗️ Building EfficientNetV2B2 classifier for {num_classes} classes...")
    
    inputs = layers.Input(shape=img_size + (3,), name="input_images")
    x = inputs
    
    # Enhanced data augmentation (only active during training)
    if include_augmentation:
        augmentation = keras.Sequential([
            layers.RandomFlip("horizontal_and_vertical"),
            layers.RandomRotation(0.25),  # ±45 degrees
            layers.RandomZoom(0.25),  # ±25%
            layers.RandomContrast(0.3),  # ±30%
            layers.RandomBrightness(0.3),  # ±30%
            layers.RandomTranslation(0.15, 0.15),  # ±15%
        ], name="augmentation")
        x = augmentation(x)
    
    # EfficientNetV2B2 base model
    base_model = tf.keras.applications.EfficientNetV2B2(
        include_top=False,
        weights="imagenet",
        include_preprocessing=True,
        input_tensor=x
    )
    
    # Freeze base model initially (for Phase 1)
    base_model.trainable = False
    
    # Classification head with strong regularization
    x = base_model.output
    x = layers.GlobalAveragePooling2D(name="global_pool")(x)
    x = layers.BatchNormalization(name="bn_1")(x)
    x = layers.Dropout(dropout_rate, name="dropout_1")(x)  # 0.4 default
    
    x = layers.Dense(512, activation='relu', 
                     kernel_regularizer=regularizers.l2(1e-4),
                     name="dense_1")(x)
    x = layers.BatchNormalization(name="bn_2")(x)
    x = layers.Dropout(dropout_rate * 0.75, name="dropout_2")(x)  # 0.3 default
    
    outputs = layers.Dense(num_classes, activation='softmax',
                          kernel_regularizer=regularizers.l2(1e-4),
                          name="predictions")(x)
    
    model = models.Model(inputs=inputs, outputs=outputs, name="PCB_Defect_Classifier")
    
    print(f"✅ Model built successfully")
    print(f"   Total parameters: {model.count_params():,}")
    
    return model, base_model


def unfreeze_base_model(base_model, unfreeze_layers=50):
    """
    Unfreeze last N layers of base model for fine-tuning
    
    Args:
        base_model: EfficientNetV2B2 base model
        unfreeze_layers: Number of layers to unfreeze from the end
    
    Returns:
        Number of unfrozen layers
    """
    base_model.trainable = True
    
    total_layers = len(base_model.layers)
    freeze_layers = max(0, total_layers - unfreeze_layers)
    
    for layer in base_model.layers[:freeze_layers]:
        layer.trainable = False
    for layer in base_model.layers[freeze_layers:]:
        layer.trainable = True
    
    unfrozen = sum([layer.trainable for layer in base_model.layers])
    
    print(f"✅ Fine-tuning configuration:")
    print(f"   Total base layers: {total_layers}")
    print(f"   Frozen layers: {freeze_layers}")
    print(f"   Unfrozen layers: {unfrozen}")
    
    return unfrozen


def load_dataset(data_dir, img_size=(260, 260), batch_size=16, seed=42):
    """
    Load dataset from directory structure
    
    Args:
        data_dir: Directory containing class subfolders
        img_size: Image size (height, width)
        batch_size: Batch size for training
        seed: Random seed for reproducibility
    
    Returns:
        train_ds, val_ds, test_ds, class_names
    """
    
    print(f"📂 Loading dataset from: {data_dir}")
    
    # Load training set (70%)
    train_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.3,
        subset="training",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'  # For label smoothing support
    )
    
    # Load validation + test set (30%)
    val_test_ds = tf.keras.utils.image_dataset_from_directory(
        data_dir,
        validation_split=0.3,
        subset="validation",
        seed=seed,
        image_size=img_size,
        batch_size=batch_size,
        label_mode='categorical'  # For label smoothing support
    )
    
    # Split into validation (20%) and test (10%)
    val_batches = tf.data.experimental.cardinality(val_test_ds)
    test_ds = val_test_ds.take(val_batches // 3)
    val_ds = val_test_ds.skip(val_batches // 3)
    
    class_names = train_ds.class_names
    
    # Performance optimization
    AUTOTUNE = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=seed).prefetch(AUTOTUNE)
    val_ds = val_ds.cache().prefetch(AUTOTUNE)
    test_ds = test_ds.cache().prefetch(AUTOTUNE)
    
    print(f"✅ Dataset loaded successfully")
    print(f"   Classes: {class_names}")
    print(f"   Train/Val/Test split: 70/20/10")
    
    return train_ds, val_ds, test_ds, class_names


def get_callbacks(phase, output_dir="output/models"):
    """
    Get training callbacks for specified phase
    
    Args:
        phase: Training phase (1 or 2)
        output_dir: Directory to save models
    
    Returns:
        List of Keras callbacks
    """
    os.makedirs(output_dir, exist_ok=True)
    
    if phase == 1:
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=10,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.001
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(output_dir, 'best_phase1_model.keras'),
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.3,
                patience=4,
                min_lr=1e-7,
                verbose=1
            )
        ]
    else:  # Phase 2
        callbacks = [
            tf.keras.callbacks.EarlyStopping(
                monitor='val_loss',
                patience=15,
                restore_best_weights=True,
                verbose=1,
                min_delta=0.00005
            ),
            tf.keras.callbacks.ReduceLROnPlateau(
                monitor='val_loss',
                factor=0.2,
                patience=5,
                min_lr=1e-8,
                verbose=1
            ),
            tf.keras.callbacks.ModelCheckpoint(
                os.path.join(output_dir, 'best_pcb_classifier_final.keras'),
                save_best_only=True,
                monitor='val_accuracy',
                mode='max',
                verbose=1
            )
        ]
    
    return callbacks
