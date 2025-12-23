# Module 3: Model Training

## Overview

Module 3 focuses on training a deep learning model for PCB defect classification. It utilizes a pre-trained EfficientNet-B0 architecture, which is fine-tuned on the cropped defect ROIs extracted in Module 2. The pipeline handles data loading, preprocessing, model definition, and the training loop with progress tracking.

## Features

✅ **Pre-trained Architecture** - Leverages EfficientNet-B0 for efficient and accurate classification  
✅ **Custom Data Loading** - Specialized dataset class for handling PCB defect ROIs  
✅ **Data Augmentation** - Online transformations to improve model robustness  
✅ **Progress Monitoring** - Real-time tracking of loss and accuracy  
✅ **Checkpointing** - Automatically saves the best model during training

## File Structure

- [dataset.py](file:///c:/Users/dheer/Desktop/infosys/milestone2/module3/dataset.py) - Custom Dataset and DataLoader implementation
- [model.py](file:///c:/Users/dheer/Desktop/infosys/milestone2/module3/model.py) - EfficientNet-B0 model configuration
- [train.py](file:///c:/Users/dheer/Desktop/infosys/milestone2/module3/train.py) - Main training loop and configuration

## Usage

### Prerequisites

Ensure you have the labeled dataset from Module 2 in the expected directory.

### Running Training

```bash
python train.py
```

This script will:
1. Load the dataset from the `newdata` or `labeled_samples` folder.
2. Initialize the EfficientNet-B0 model.
3. Run the training loop for the specified number of epochs.
4. Save the training history and the best model weights.

## Configuration

Key parameters in `train.py`:
- `BATCH_SIZE`: Number of images per training step (default: 32)
- `LEARNING_RATE`: Optimizer step size (default: 0.001)
- `EPOCHS`: Total training iterations (default: 20)
- `IMAGE_SIZE`: Input dimensions for the model (224x224)

## Outputs

Training results are typically saved to the `outputs` directory:
- `best_model.pth` - Saved model weights with the highest validation accuracy
- `train_history.csv` - Logging of epoch-wise metrics
- `train_curves.png` - Visualization of accuracy and loss over time

## Next Steps

After training, proceed to [Module 4: Evaluation](file:///c:/Users/dheer/Desktop/infosys/milestone2/module4/README.md) to assess the model's performance on the test set.
