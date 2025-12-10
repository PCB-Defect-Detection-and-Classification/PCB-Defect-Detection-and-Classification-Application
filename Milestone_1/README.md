PCB Defect Detection and Classification (Milestone 1)
📌 PCB Defect Detection and Classification

Milestone 1: Image Pre-processing & Defect ROI Extraction

This project is part of my internship task for building an AI-based PCB Defect Detection System.
Milestone 1 focuses on:

Loading PCB template (defect-free) and test (defective) images

Image subtraction and thresholding

Creating binary masks

Cleaning masks using morphological operations

Detecting defect regions

Extracting and saving ROI (Region of Interest) patches

Visualizing all processing steps

This repository contains the complete working implementation for Milestone 1.

🚀 Features Implemented in Milestone 1
✔ Load Template and Test Images

The system reads a defect-free PCB image and a defective PCB image for comparison.

✔ Image Subtraction

The template and test image differences help identify potential defect regions.

✔ Otsu Thresholding

Automatically creates binary masks from grayscale difference images.

✔ Morphological Operations

Removes noise and improves segmentation using:

Opening (erosion + dilation)

Additional dilation

✔ Contour Detection

Contours represent defect areas on the PCB.

✔ Automatic ROI Extraction

For each contour:

Extracts bounding box

Crops defect region

Resizes to 128×128

Saves ROI as PNG

✔ Visualization

The script displays:

Template image

Test image

Raw mask

Cleaned mask

📂 Project Structure
PCB_Defect/
│
├── milestone1.py
├── README.md
│
└── data/
    ├── template/
    │    └── template_01.JPG
    ├── test/
    │    └── test_01.jpg
    ├── masks/
    │    └── mask_01.png
    ├── masks_clean/
    │    └── mask_clean_01.png
    ├── rois/
    │    ├── roi_0.png
    │    ├── roi_1.png
    │    └── ...
    ├── dataset/        ← (ignored from GitHub)
    └── rotation/

🧠 How Milestone 1 Works
🔹 Step 1 — Load Images
template, test = load_images()


Both images are resized to match if necessary.

🔹 Step 2 — Subtract & Threshold
diff = cv2.absdiff(test_gray, template_gray)
_, mask = cv2.threshold(diff_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)


This creates the raw defect mask.

🔹 Step 3 — Clean Mask
mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
mask_clean = cv2.dilate(mask_clean, kernel)


Removes noise and sharpens connected defect regions.

🔹 Step 4 — Extract ROI Patches
contours, _ = cv2.findContours(mask_clean, ...)


Bounding boxes are extracted and saved as:

data/rois/roi_0.png
data/rois/roi_1.png
...


These ROI patches will be used in Milestone 2 for classification.

▶️ How to Run
1. Install dependencies
pip install opencv-python numpy matplotlib

2. Run the script
python milestone1.py

Output will include:

mask_01.png

mask_clean_01.png

ROI crops inside data/rois/

Visualization window

Raw difference mask

Cleaned mask

ROI defect patches

📊 Milestone Workflow Diagram
flowchart TD

A[Start] --> B[Load Template Image]
A --> C[Load Test Image]

B --> D[Resize if Necessary]
C --> D

D --> E[Convert to Grayscale]
E --> F[Image Subtraction]

F --> G[Gaussian Blur]
G --> H[Otsu Thresholding → Raw Mask]

H --> I[Morphological Cleaning]
I --> J[Clean Mask Output]

J --> K[Contour Detection]
K --> L[Extract Defect Bounding Boxes]

L --> M[Crop ROI Patches]
M --> N[Save ROIs in data/rois]

N --> O[Visualization]
O --> P[End]

This diagram:

Clearly explains the complete flow

Is recruiter/internship friendly

Looks professional on GitHub

Works perfectly in README because GitHub supports Mermaid diagrams

📘 Milestone Progress
Milestone	Status	Description
1	✅ Completed	Difference mask + ROI extraction
2	⏳ Pending	ROI classification model (CNN/EfficientNet)
3	⏳ Pending	Full pipeline integration + reporting
💡 Next Steps (Milestone 2 Preview)

Train a classifier on ROI images
Use CNN / EfficientNet to detect defect type
Label ROIs automatically

🧑‍💻 Author
Shlok Biyani
