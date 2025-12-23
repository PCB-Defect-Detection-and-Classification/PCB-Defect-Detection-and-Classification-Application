# Module 4: Model Evaluation

## Overview

Module 4 provides the tools to evaluate the performance of the trained PCB defect classification model. It runs the model on a dedicated test set and generates comprehensive metrics and visualizations to assess its accuracy and reliability across different defect types.

## Features

✅ **Full Metrics Suite** - Calculates Accuracy, Precision, Recall, and F1-score  
✅ **Confusion Matrix** - Visualizes class-wise performance and misclassifications  
✅ **Classification Report** - Detailed per-class breakdown of performance metrics  
✅ **Error Analysis** - Identifies which defect types are most frequently confused

## File Structure

- [evaluate.py](file:///c:/Users/dheer/Desktop/infosys/milestone2/module4/evaluate.py) - Main evaluation script

## Usage

### Prerequisites

- A trained model checkpoint (e.g., `best_model.pth` from Module 3).
- A test dataset organized in labeled folders.

### Running Evaluation

```bash
python evaluate.py
```

This script will:
1. Load the trained model.
2. Run inference on the test dataset.
3. Compare predictions against ground truth labels.
4. Generate evaluation reports and visualizations.

## Key Metrics Explained

- **Accuracy**: Overall percentage of correct classifications.
- **Precision**: For a given class, how many predicted as that class were actually correct.
- **Recall**: For a given class, how many actual instances were correctly identified.
- **F1-Score**: The harmonic mean of precision and recall, providing a balanced metric.

## Outputs

Evaluation results are saved to the `outputs` or current directory:
- `confusion_matrix.png` - Visual representation of the model's performance on each class.
- `evaluation_report.txt` - Text file containing the precision, recall, and F1-score for every defect type.

## Next Steps

Once the model is verified, you can proceed to [Module 5: Dashboard](file:///c:/Users/dheer/Desktop/infosys/milestone3/module5/README.md) to integrate the model into a web-based user interface.
