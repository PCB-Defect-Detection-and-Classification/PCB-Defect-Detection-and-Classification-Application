# Module 6: Pipeline Integration

## Overview

Module 6 is the final integration layer that combines all previous modules into a cohesive, end-to-end PCB defect detection and classification pipeline. It allows for processing a raw PCB image through the entire flow—alignment, detection, ROI extraction, and classification—within a single execution.

## Features

✅ **End-to-End Processing** - Seamless flow from raw image to classified results  
✅ **Modular Design** - Leverages components from Module 1 (Detection), Module 2 (ROI Extraction), and Module 3 (Classification)  
✅ **Logging & Reporting** - Detailed logs for each stage of the pipeline  
✅ **CLI Interface** - Command-line tool for batch processing or single image analysis

## File Structure

- [pipeline.py](file:///c:/Users/dheer/Desktop/infosys/milestone3/module6/pipeline.py) - Orchestrates the full detection and classification workflow

## Workflow

1. **Alignment & Detection (Module 1)**: Compares the test PCB with a template to identify potential defect regions.
2. **ROI Extraction (Module 2)**: Detects contours in the difference map and extracts cropped regions for classification.
3. **Classification (Module 3/4)**: Uses the trained EfficientNet-B0 model to predict the defect type for each cropped region.
4. **Final Results**: Outputs an annotated image and a structured report of all findings.

## Usage

### Prerequisites

Ensure all module dependencies are installed and the trained model weights are present.

### Running the Integrated Pipeline

```bash
python pipeline.py --test_image path/to/image.jpg --template_image path/to/template.jpg
```

This will:
1. Align the images and generate a binary difference map.
2. Extract all significant defect ROIs.
3. Classify each ROI using the deep learning model.
4. Save the results and visualizations to a specified output folder.

## Integration Highlights

- **Standardized Interfaces**: Each module's outputs feed directly into the next stage.
- **Robustness**: Handles various defect types and PCB orientations through alignment.
- **Scalability**: Can be easily adapted for different PCB designs and defect classes.

## Conclusion

The integrated pipeline represents the complete solution for automated PCB defect inspection, moving from low-level image processing to high-level semantic classification.
