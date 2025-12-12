# Milestone 1: Dataset Preparation and Image Processing

This milestone contains two modules for PCB defect detection using classical computer vision techniques.

## Structure

```
milestone1/
├── module1/          # Dataset Setup and Image Subtraction
├── module2/          # Contour Detection and ROI Extraction
└── README.md         # This file
```

## Module 1: Dataset Setup and Image Subtraction

### Files
- `milestone1_image_processing.py` - Main processing pipeline
- `run_milestone1.py` - Execution script
- `dataset_inspector.py` - Dataset analysis utility

### Features
- Dataset inspection and preprocessing
- Image alignment using feature matching (ORB)
- Image subtraction for defect difference maps
- Otsu thresholding
- Morphological filtering (erosion + dilation)
- Contour extraction

### Usage
```bash
cd module1
python run_milestone1.py
```

## Module 2: Contour Detection and ROI Extraction

### Files
- `module2_roi_extraction.py` - ROI extraction pipeline
- `run_module2.py` - Execution script

### Features
- Contour detection using OpenCV
- Bounding box extraction
- Individual defect region cropping
- Automatic labeling for training data
- Visualization of contours and bounding boxes
- Evaluation metrics

### Usage
```bash
cd module2
python run_module2.py
```

## Dependencies

See `requirements.txt` in the root directory:
- opencv-python >= 4.8.0
- numpy >= 1.24.0
- matplotlib >= 3.7.0
- scikit-image >= 0.21.0
- pyyaml >= 6.0

## Outputs

Both modules generate outputs in their respective output directories:
- `milestone1_outputs/` - Module 1 outputs
- `module2_outputs/` - Module 2 outputs

Sample outputs are available in the `sample_outputs/` folder in the root directory.

## Integration

Module 2 builds on Module 1 outputs:
1. Module 1 processes images and generates binary defect maps
2. Module 2 uses these binary images to extract individual defect ROIs
3. ROIs are labeled and organized for model training

## Results

- **Module 1**: Successfully processes template-defect image pairs with alignment and subtraction
- **Module 2**: Extracts individual defect ROIs with bounding boxes and labels them for training

