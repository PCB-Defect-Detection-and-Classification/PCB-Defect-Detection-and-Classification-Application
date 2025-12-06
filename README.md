# 🛠️ PCB Defect Detection — Milestone 1

### Internship Project: Vision-Based PCB Quality Inspection  
**Status:** ✔ Completed  
**Name:** Rochan Shah  
**Domain:** Image Processing | OpenCV

---

## 📌 Goal of Milestone-1
To detect and localize manufacturing defects on Printed Circuit Boards (PCBs) using:

- Golden Template (Perfect PCB)
- Test Image (PCB with defects)
- OpenCV-based Image Subtraction (No ML model yet)

This milestone only focuses on **defect visualization**, not classification.

---

## 🎯 What We Did

| Step | Work Done |
|------|-----------|
| 1️⃣ | Loaded template & defective PCB images |
| 2️⃣ | Subtracted template from test image |
| 3️⃣ | Generated defect mask using Otsu threshold |
| 4️⃣ | Removed noise using Morphology |
| 5️⃣ | Detected contours & drew bounding boxes |
| 6️⃣ | Cropped defects as ROIs for CNN training |

➡ Output: **Automated defect localization successfully implemented** ✔

---

## 📂 Dataset Structure Used

```
PCB_DATASET/
 ├── PCB_USED/ ➝ Defect-free reference images (01.JPG, 02.JPG…)
 └── images/   ➝ Test PCB images grouped by defect type
       ├── Missing_hole/
       ├── Spur/
       ├── Short/
       ├── Mouse_bite/
       ├── Open_circuit/
       └── Spurious_copper/
```

Example filename:
```
12_missing_hole_08.jpg → uses template 12.JPG
```

---

## 🔍 Results (Visual Proof)

### ✔ Example: Missing Hole Defect

| Template | Test Image |
|---------|------------|
| Template image used for comparison | Test image with missing hole defect |

| Threshold Mask | Cleaned Mask | Final Detection |
|----------------|---------------|----------------|
| <img src="output/masks/threshhold_defect_mask.png" width="280"/> | <img src="output/masks/cleaned_mask.png" width="280"/> | <img src="output/defectContours.png" width="280"/> |

📌 Bright areas detected as defects  
📌 Bounding boxes correctly highlight missing hole position

---

### ✔ ROI Extraction Output (Defect Crops)

These patches will be used to train deep learning classifier in Milestone-2 👇

<img src="output/cropped/12_Missing_hole_0.png" width="150"/>
<img src="output/cropped/12_Missing_hole_1.png" width="150"/>
<img src="output/cropped/12_Missing_hole_2.png" width="150"/>
<img src="output/cropped/12_Missing_hole_3.png" width="150"/>
<img src="output/cropped/12_Missing_hole_4.png" width="150"/>

---

## 📦 Files in This Repository

```
pcb_defect_detection/
 ├── src/
 │    ├── processing.py   # Image processing and defect detection
 │    └── extraction.py   # Feature extraction and analysis
 ├── notebook/
 │    └── PCB_defect_detection.ipynb
 ├── output/
 │    ├── masks/
 │    │    ├── threshhold_defect_mask.png
 │    │    └── cleaned_mask.png
 │    ├── cropped/
 │    │    ├── 12_Missing_hole_0.png
 │    │    ├── 12_Missing_hole_1.png
 │    │    ├── 12_Missing_hole_2.png
 │    │    ├── 12_Missing_hole_3.png
 │    │    └── 12_Missing_hole_4.png
 │    └── defectContours.png
 ├── main.py
 ├── requirements.txt
 └── README.md
```

🔹 Dataset not included due to size  
🔹 Code paths can be updated based on system location

---

## ▶️ Run Instructions

```
pip install -r requirements.txt
python main.py
```

---

## 🏁 Milestone-1 Conclusion

✔ Successfully implemented classical image-processing approach  
✔ Defect masks & locations generated automatically  
✔ ROI dataset ready for CNN-based Milestone-2 training

---

## 👤 Author
**Rochan Shah**  
