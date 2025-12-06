# Milestone 1: Dataset Preparation and Image Processing

## Overview

This milestone implements the initial phase of PCB defect detection using image subtraction and classical computer vision techniques.

## Module 1: Dataset Setup and Image Subtraction

### Tasks Completed

1. **Dataset Setup and Inspection**
   - Comprehensive dataset inspection utility
   - Statistics generation for all dataset splits
   - Defect type distribution analysis

2. **Image Alignment**
   - Feature-based alignment using ORB detector
   - Homography-based transformation
   - Automatic alignment of test images to template images

3. **Image Subtraction**
   - Absolute difference computation between template and test images
   - Gaussian blur for noise reduction
   - Generation of defect difference maps

4. **Thresholding**
   - Otsu's automatic thresholding method
   - Binary image generation from difference maps

5. **Morphological Filtering**
   - Erosion filter to remove noise
   - Dilation filter to connect nearby defect regions
   - Structuring element optimization

6. **Contour Extraction**
   - External contour detection
   - Area-based filtering
   - Defect region identification

## Files Structure

```
.
├── milestone1_image_processing.py  # Main processing pipeline
├── dataset_inspector.py            # Dataset analysis utility
├── requirements.txt                # Python dependencies
├── README_MILESTONE1.md           # This file
└── milestone1_outputs/            # Generated outputs
    ├── aligned_images/            # Aligned test images
    ├── subtraction_maps/          # Difference maps
    ├── thresholded/               # Binary images after thresholding
    ├── filtered/                  # Images after morphological filters
    ├── contours/                  # Contour visualizations
    ├── defect_masks/              # Binary defect masks
    ├── visualizations/            # Complete processing visualizations
    ├── dataset_stats.json         # Dataset statistics
    └── processing_results.json    # Processing results and metrics
```

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Inspect Dataset

```bash
python dataset_inspector.py
```

This will generate a comprehensive report of the dataset structure, statistics, and defect distributions.

### 2. Run Main Processing Pipeline

```bash
python milestone1_image_processing.py
```

This will:
- Inspect the dataset
- Process image pairs through the complete pipeline
- Generate all intermediate outputs
- Create comprehensive visualizations
- Save processing results and statistics

## Processing Pipeline

The complete pipeline follows these steps:

1. **Load Images**: Load template and test image pairs
2. **Align Images**: Use feature matching to align test image to template
3. **Subtract Images**: Compute absolute difference to highlight defects
4. **Threshold**: Apply Otsu's method to create binary image
5. **Filter**: Apply erosion and dilation to clean up noise
6. **Extract Contours**: Identify defect regions
7. **Generate Masks**: Create binary masks for defect regions
8. **Visualize**: Create comprehensive visualization of all steps

## Outputs

### Deliverables

1. **Cleaned and Aligned Dataset**
   - Aligned images saved in `milestone1_outputs/aligned_images/`

2. **Subtraction and Thresholding Script**
   - Main script: `milestone1_image_processing.py`
   - All processing functions are modular and reusable

3. **Sample Defect-Highlighted Images**
   - Complete visualizations in `milestone1_outputs/visualizations/`
   - Individual processing steps saved in respective directories

## Evaluation Criteria

- ✓ **Accurate Defect Mask Generation**: Defect masks are generated with proper contour extraction and filtering
- ✓ **Proper Image Alignment**: Feature-based alignment ensures template and test images are properly registered
- ✓ **Subtraction Clarity**: Difference maps clearly highlight defect regions after preprocessing

## Defect Types Supported

The dataset includes 6 defect types:
- `mouse_bite`: Defects caused by improper routing
- `spur`: Extra copper traces
- `missing_hole`: Missing drilled holes
- `short`: Short circuits between traces
- `open_circuit`: Broken connections
- `spurious_copper`: Unwanted copper deposits

## Notes

- The image pair matching algorithm uses filename patterns to identify template-test pairs
- Default processing uses morphological kernel size of 3x3
- Minimum contour area threshold is set to 50 pixels (adjustable)
- Processing results include statistics on detected defects

## Next Steps (Future Milestones)

- Milestone 2: Deep learning model training for defect classification
- Integration of classical CV with deep learning approaches
- Real-time defect detection pipeline

