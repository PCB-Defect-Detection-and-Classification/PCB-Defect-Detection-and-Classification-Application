# Module 2: Contour Detection and ROI Extraction

## Overview

Module 2 builds on Module 1's defect detection to extract individual defect regions (ROIs) for model training. This module implements precise contour detection, bounding box extraction, and ROI cropping with proper labeling.

## Features

✅ **Contour Detection** - OpenCV-based contour detection with area filtering  
✅ **Bounding Box Extraction** - Accurate bounding boxes with configurable padding  
✅ **ROI Cropping** - Individual defect region extraction  
✅ **Labeling System** - Automatic defect type labeling for training data  
✅ **Visualization** - Contours and bounding boxes visualization  
✅ **Evaluation Metrics** - ROI precision and accuracy metrics

## Tasks Completed

### 1. Contour Detection
- Uses OpenCV's `findContours()` with `RETR_EXTERNAL` mode
- Filters contours by minimum area (default: 50 pixels)
- Supports maximum area filtering to exclude large false positives

### 2. Bounding Box Extraction
- Extracts tight bounding rectangles for each contour
- Adds configurable padding (default: 10 pixels)
- Handles edge cases (boundary clipping)

### 3. ROI Cropping
- Crops individual defect regions from original images
- Preserves image quality and format
- Saves cropped ROIs with unique identifiers

### 4. Labeling System
- Automatically extracts defect labels from image paths
- Organizes ROIs into labeled folders by defect type
- Creates YOLO-format annotations for training

### 5. Visualization
- Visualizes contours in green
- Draws bounding boxes in red with ROI labels
- Creates comprehensive visualization images

### 6. Evaluation Metrics
- Total ROIs extracted
- Average ROIs per image
- ROI area statistics (mean, median, std dev)
- Aspect ratio analysis
- Precision metrics

## Usage

### Quick Start

```bash
python run_module2.py
```

This will:
1. Load Module 1 processed images
2. Detect contours in binary images
3. Extract bounding boxes
4. Crop individual ROIs
5. Label and organize ROIs by defect type
6. Generate visualizations
7. Calculate evaluation metrics

### Using the API

```python
from module2_roi_extraction import ROIExtractor

# Initialize extractor
extractor = ROIExtractor(output_dir="my_outputs")

# Extract ROIs from binary image
result = extractor.extract_rois_from_binary(
    original_image=original_img,
    binary_image=binary_img,
    image_name="defect_001",
    defect_label="missing_hole",
    min_area=50,
    padding=10
)

# Create labeled dataset
extractor.create_labeled_sample_dataset([result])
```

## Output Structure

```
module2_outputs/
├── cropped_rois/              # Individual defect ROIs
│   ├── sample_01_roi_001.jpg
│   ├── sample_01_roi_002.jpg
│   └── ...
├── contour_visualizations/    # Contour and bbox visualizations
│   ├── sample_01_contours.jpg
│   └── ...
├── annotations/               # YOLO-format annotations
│   ├── sample_01.txt
│   └── ...
├── labeled_samples/           # Organized by defect type
│   ├── missing_hole/
│   ├── mouse_bite/
│   ├── open_circuit/
│   ├── short/
│   ├── spur/
│   ├── spurious_copper/
│   └── dataset_info.json
├── roi_extraction_results.json
└── evaluation_metrics.json
```

## Defect Types Supported

1. **missing_hole** - Missing drilled holes
2. **mouse_bite** - Improper routing defects
3. **open_circuit** - Broken connections
4. **short** - Short circuits
5. **spur** - Extra copper traces
6. **spurious_copper** - Unwanted copper deposits

## Evaluation Metrics

The module calculates:

- **Total ROIs Extracted**: Total number of defect regions found
- **Average ROIs per Image**: Mean number of defects per image
- **Average ROI Area**: Mean pixel area of detected defects
- **Median ROI Area**: Median pixel area for robustness
- **Average Aspect Ratio**: Width/height ratio of bounding boxes
- **ROI Area Standard Deviation**: Variability in defect sizes

## Results

From processing 10 sample images:
- **32 ROIs extracted** (3.20 per image on average)
- **Average ROI area**: 619.16 pixels
- **Median ROI area**: 586.50 pixels
- **Average aspect ratio**: 1.16 (nearly square)

## Integration with Module 1

Module 2 seamlessly integrates with Module 1 outputs:
1. Uses Module 1's binary images (after thresholding and filtering)
2. Processes aligned images from Module 1
3. Builds on defect detection pipeline

## Bounding Box Format

Annotations are saved in YOLO format:
```
class_id center_x center_y width height
```
All coordinates are normalized (0-1 range).

## Parameters

### Contour Detection
- `min_area`: Minimum contour area in pixels (default: 50)
- `max_area`: Maximum contour area in pixels (None = no limit)

### Bounding Box
- `padding`: Pixels to add around bounding box (default: 10)

## Next Steps

Module 2 outputs can be used for:
- **Model Training**: Labeled ROIs ready for CNN training
- **Data Augmentation**: Individual ROIs can be augmented
- **Fine-grained Analysis**: Detailed defect characterization
- **Quality Control**: Automated defect inspection

## Notes

- ROIs are saved in original image format (JPG)
- Annotations follow YOLO format for compatibility
- Visualization images include both contours and bounding boxes
- All coordinates are validated to stay within image bounds

