# Technical Documentation: PCB Defect Detection System

## 1. System Overview

The PCB Defect Detection System is an end-to-end automated solution designed to identify and classify defects in Printed Circuit Boards (PCBs). It combines computer vision techniques for image alignment and defect localization with deep learning for precise defect classification.

## 2. Architecture

The system follows a modular microservice-like architecture:

- **Module 1 (Image alignment & Preprocessing)**: Uses ORB feature matching and Homography to align the test image with a reference template.
- **Module 2 (ROI Extraction)**: Performs image subtraction (Template - Test) to highlight differences. Contours are detected to isolate Defect Regions of Interest (ROIs).
- **Module 3 & 4 (Classification Model)**:
    - **Backbone**: EfficientNet-B0 (Pre-trained on ImageNet).
    - **Input**: 300x300 RGB images (cropped ROIs).
    - **Output**: 6 Classes (Missing Hole, Mouse Bite, Open Circuit, Short, Spur, Spurious Copper).
- **Module 5/7 (Web Interface)**: A Flask-based web server that orchestrates the pipeline and provides a user-friendly dashboard.

## 3. Algorithmic Pipeline

### 3.1. Alignment
```python
# Key Steps
1. Detect ORB features in Template and Test images.
2. Match features using Hamming distance.
3. Compute Homography matrix (M).
4. Warp Test image to match Template perspective.
```

### 3.2. Defect Localization
```python
# Key Steps
1. Compute Absolute Difference: |Template - Aligned Test|
2. Thresholding: Otsu's method to binary mask.
3. Morphological Operations: Opening/Dilation to remove noise.
4. Contour Detection: Extract bounding boxes of potential defects.
```

### 3.3. Classification
Each bounding box is cropped, resized to 300x300, normalized, and passed through the EfficientNet-B0 model to obtain the defect class and confidence score.

## 4. Technology Stack

- **Language**: Python 3.9+
- **Deep Learning**: PyTorch, Torchvision
- **Computer Vision**: OpenCV (cv2)
- **Web Backend**: Flask
- **Frontend**: HTML5, CSS3, JavaScript (Vanilla)
- **Data Handling**: Numpy, Pandas

## 5. Performance Optimization

- **EfficientNet-B0**: Chosen for its balance between accuracy and inference speed (approx. 5.3M parameters).
- **Batch Processing**: The pipeline processes all ROIs in a loop (can be batched for GPU acceleration).
- **Caching**: The web app uses temporary session storage for export retrieval.
