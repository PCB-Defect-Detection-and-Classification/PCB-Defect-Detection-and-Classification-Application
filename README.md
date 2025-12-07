# PCB Defect Detection & Classification System

**Internship Project: AI-Based PCB Defect Detection**  
**Phase: Milestone 1 - Image Processing & Dataset Preparation**  

## 📖 Project Overview

The objective of this project is to develop an automated system capable of identifying and classifying defects on Printed Circuit Boards (PCBs). In the electronics manufacturing industry, manual inspection is slow and prone to error. This solution leverages Computer Vision (for localization) and Deep Learning (for classification) to automate quality assurance.

This repository contains the deliverables for Milestone 1, which focuses on building the foundational image processing pipeline and preparing the data for the neural network. 

## 🎯 Milestone 1 Objectives

The goal of this phase was to implement Modules 1 & 2 from the project roadmap:

- **Module 1 (Defect Localization)**:  
  Implement a reference-based subtraction algorithm to detect anomalies between a "Golden Template" and a "Test Image."
  
- **Module 2 (ROI Extraction)**:  
  Prepare a clean, labeled dataset by extracting Ground Truth Regions of Interest (ROIs) from the DeepPCB dataset to train the CNN in Milestone 2.

## ⚙️ Methodology & Technical Approach

### 1. The Detection Pipeline (Module 1)

This module implements the core logic that identifies defects using image subtraction. The process relies on comparing a perfect reference image to the board being inspected.

**Algorithm Steps:**
1. **Image Alignment**: Use computer vision techniques (ORB/Homography) to align the test image precisely with the template.
2. **Image Subtraction**: Calculate pixel-wise absolute difference: `Diff(x,y) = |Template(x,y) - Test(x,y)|`
3. **Grayscale Conversion**: Simplifies subsequent processing steps.
4. **Otsu's Thresholding**: Automatically finds the optimal threshold to separate the difference regions (potential defects) from image noise.
5. **Morphological Filtering**: Apply Opening (to remove small white noise) and Dilation/Closing (to solidify defect regions).
6. **Contour Extraction**: Draw bounding boxes around the connected components identified as detected defects.

**Outcome**: Demonstrates that computer vision alone can localize defects like "Missing Holes" or "Spurs" without human intervention. [web:12]

### 2. The Training Data Generator (Module 2)

This module generates labeled ROIs for training a Convolutional Neural Network (CNN).

**Process:**
1. Parse XML annotation files from the DeepPCB dataset.
2. Extract verified bounding box coordinates (`xmin, ymin, xmax, ymax`).
3. Crop the corresponding regions of interest (ROIs) from the raw images.
4. Automatically sort crops into class-specific folders (e.g., `Mouse_bite`, `Open_circuit`, `Short`).

**Outcome**: A dataset of 2,953 high-quality, pre-labeled images ready for CNN training. [web:12]

## 💻 Setup & Usage

### Prerequisites
- Python 3.10 or higher
- DeepPCB Dataset (must include images, PCB_USED, and Annotations) [web:12]

## 📊 Results

### Output 1: Visual Verification (Module 1)
The system successfully identifies defects in testing. It generates Difference Maps and Binary Masks highlighting defects.  

### Output 2: Labeled Dataset (Module 2)
Processed 693 image pairs from DeepPCB. Generated a balanced dataset:

| Defect Class      | Samples Extracted |
|-------------------|-------------------|
| Missing Hole      | ~497             |
| Mouse Bite        | ~492             |
| Open Circuit      | ~482             |
| Short             | ~491             |
| Spur              | ~488             |
| Spurious Copper   | ~503             |
| **Total**         | **~2,953**       | [web:12]

## 🔍 Example: Missing Hole Defect

<img width="1990" height="990" alt="Image" src="https://github.com/user-attachments/assets/7b3e724b-2dc0-4370-95bf-94be6cf15d74" />


## 🔜 Next Steps (Milestone 2)

- **Data Augmentation**: Increase dataset size via techniques like rotations and flips.
- **Model Architecture**: Implement a Convolutional Neural Network (CNN - e.g., ResNet).
- **Training**: Train the model to classify ROIs extracted in this milestone.
- **Evaluation**: Achieve target classification accuracy >95%.

