# Sample Outputs

This folder contains sample outputs from Module 1 and Module 2 to demonstrate the pipeline results.

## Module 1 Outputs

### Visualizations
- `sample_01_complete.jpg` - Complete processing visualization showing all 8 steps:
  1. Template Image
  2. Test Image (Original)
  3. Test Image (Aligned)
  4. Difference Map
  5. After Otsu Thresholding
  6. After Morphological Filters
  7. Contours Detection
  8. Defect Highlight

- `sample_02_complete.jpg` - Another complete processing example

## Module 2 Outputs

### Contour Visualizations
- `sample_01_contours.jpg` - Visualization showing detected contours (green) and bounding boxes (red)
- `sample_02_contours.jpg` - Another contour visualization example

### Cropped ROIs
- `sample_01_roi_001.jpg` - Individual defect ROI extracted from sample 01
- `sample_01_roi_002.jpg` - Another defect ROI from sample 01

These samples demonstrate:
- Successful defect detection and alignment
- Accurate contour detection
- Precise bounding box extraction
- Individual ROI cropping for training data

## Module 3 Outputs (Training)
- `train_curves.png` - Training/validation loss and accuracy curves
- `train_history.json` - Training/validation history (loss/acc per epoch)

## Module 4 Outputs (Evaluation)
- `confusion_matrix.png` - Confusion matrix for test evaluation
- `evaluation_report.txt` - Test accuracy and classification report

Additional highlights:
- Training stability and metrics logging
- Evaluation metrics and confusion matrix for quick reference

