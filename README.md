# PCB Defect Detection - Milestone 1

## Project Overview
**Status:** ✔ Completed  
**Name:** Rochan Shah  
**Domain:** Image Processing | OpenCV

## Objective
Detect and localize manufacturing defects on Printed Circuit Boards (PCBs) using:
- Golden Template (Perfect PCB)  
- Test Image (PCB with defects)
- OpenCV-based Image Subtraction

This milestone focuses on defect visualization and localization.

## Implementation Steps

1. Load template and defective PCB images
2. Subtract template from test image  
3. Generate defect mask using Otsu threshold
4. Remove noise using morphological operations
5. Detect contours and draw bounding boxes
6. Crop defects as ROIs for future CNN training

Result: Automated defect localization successfully implemented

---

## Dataset Structure

```
PCB_DATASET/
 ├── PCB_USED/     # Template images (01.JPG, 02.JPG, etc.)
 └── images/       # Test images grouped by defect type
       ├── Missing_hole/
       ├── Spur/
       ├── Short/
       ├── Mouse_bite/
       ├── Open_circuit/
       └── Spurious_copper/
```

Filename format: `12_missing_hole_08.jpg` uses template `12.JPG`

## Results

### Example: Missing Hole Detection

| Threshold Mask | Cleaned Mask | Final Detection |
|----------------|---------------|----------------|
| <img src="output/masks/threshhold_defect_mask.png" width="280"/> | <img src="output/masks/cleaned_mask.png" width="280"/> | <img src="output/defectContours.png" width="280"/> |

- Bright areas indicate detected defects
- Bounding boxes highlight defect positions

### ROI Extraction (Defect Crops)

These extracted patches can be used for CNN training in Milestone-2:

<img src="output/cropped/12_Missing_hole_0.png" width="150"/>
<img src="output/cropped/12_Missing_hole_1.png" width="150"/>
<img src="output/cropped/12_Missing_hole_2.png" width="150"/>
<img src="output/cropped/12_Missing_hole_3.png" width="150"/>
<img src="output/cropped/12_Missing_hole_4.png" width="150"/>

---

## Project Structure

```
pcb_defect_detection/
 ├── src/
 │    ├── processing.py   # Image processing functions
 │    ├── extraction.py   # ROI extraction functions  
 │    └── utils.py        # Dataset utilities
 ├── notebook/
 │    └── PCB_defect_detection.ipynb
 ├── output/
 │    ├── masks/          # Generated masks
 │    ├── cropped/        # Extracted defect ROIs
 │    └── results/        # Detection results
 ├── main.py              # Main processing script
 ├── test_system.py       # Testing script
 ├── config.ini          # Configuration file
 ├── requirements.txt
 └── README.md
```

Note: Dataset not included due to size

## Usage

### Install dependencies
```
pip install -r requirements.txt
```

### Process entire dataset
```
python main.py --dataset /path/to/PCB_DATASET
```

### Process single image
```
python main.py --template template.jpg --test test_image.jpg
```

### Auto-detect dataset
```
python main.py
```

## Conclusion

- Successfully implemented image processing approach
- Automated defect detection and localization  
- Generated ROI dataset for future CNN training

## Author
Rochan Shah  
