# 🔬 Milestone 3: Web Application for PCB Defect Detection

## 📌 Overview

Milestone 3 delivers a **complete, production-ready web application** that integrates defect detection and classification into an intuitive user interface. Built with Streamlit, this application combines the image processing pipeline from Milestone 1 and the CNN classification model from Milestone 2 into a seamless, interactive experience.

## 🎯 Learning Objectives

### Module 5: Frontend UI for Image Upload and Visualization
- ✅ Build responsive web interface using Streamlit framework
- ✅ Implement drag-and-drop image upload functionality
- ✅ Create real-time visualization of detection pipeline
- ✅ Display annotated results with bounding boxes and labels
- ✅ Provide multi-tab interface for comprehensive analysis

### Module 6: Backend Inference Pipeline
- ✅ Modularize image processing and model inference functions
- ✅ Integrate trained CNN model for defect classification
- ✅ Implement efficient batch processing capabilities
- ✅ Optimize pipeline for low-latency inference
- ✅ Connect backend seamlessly to frontend inputs

---

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Web Application (app.py)                  │
│  ┌────────────────────────────────────────────────────────┐ │
│  │  Upload Interface  │  Parameter Config  │  Results View │ │
│  └────────────────────────────────────────────────────────┘ │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│          Backend Inference (backend_inference.py)            │
│  ┌──────────────────────────────────────────────────────┐   │
│  │  DefectDetector Class                                │   │
│  │  • Load & preprocess images                          │   │
│  │  • Detect defects (template subtraction)             │   │
│  │  • Classify defects (CNN model)                      │   │
│  │  • Generate visualizations                           │   │
│  └──────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                            ↓
┌─────────────────────────────────────────────────────────────┐
│              Core Processing (src/ modules)                  │
│  • extraction.py    • processing.py    • classifier.py      │
└─────────────────────────────────────────────────────────────┘
```

---

## 📂 Project Structure

```
PCB_DEFECT_DETECTION/
├── .gitignore                      # Git ignore rules
├── COMPLETE_PROJECT_GUIDE.md       # Comprehensive project documentation
├── Milestone_3/                    # Backend inference modules
│   ├── backend_inference.py        # 550+ lines: Complete inference engine
│   ├── config.py                   # Configuration and parameters
│   ├── utils.py                    # Helper functions for image processing
│   ├── test_backend.py             # Backend verification tests
│   ├── __init__.py                 # Package initialization
│   ├── screenshots/                # Application UI screenshots
│   │   ├── Screenshot 2026-01-07 145659.png
│   │   ├── Screenshot 2026-01-07 145745.png
│   │   ├── Screenshot 2026-01-07 150837.png
│   │   ├── Screenshot 2026-01-07 151022.png
│   │   └── Screenshot 2026-01-07 151046.png
│   └── README.md                   # This file - Milestone 3 documentation
└── pcb_defect_detection/           # Main application directory
    ├── app.py                      # 465+ lines: Streamlit web interface
    ├── main.py                     # Main execution script
    ├── predict.py                  # Inference script
    ├── train_classifier.py         # Model training script
    ├── run_complete_pipeline.py    # Complete pipeline execution
    ├── requirements.txt            # Python dependencies
    ├── README.md                   # Main project documentation
    ├── src/                        # Core processing modules
    │   ├── classifier.py           # Classification utilities
    │   ├── extraction.py           # Feature extraction
    │   ├── processing.py           # Image processing functions
    │   ├── training.py             # Model training utilities
    │   └── utils.py                # Helper functions
    ├── notebook/                   # Jupyter notebooks
    │   └── PCB_defect_detection_(1).ipynb
    └── output/                     # Output directory
        ├── models/                 # Trained models
        │   └── pcb_defect_model.keras
        └── results/                # Generated results
```

---

## 🚀 Quick Start Guide

### Prerequisites
- Python 3.8 or higher
- 4GB+ RAM recommended
- Modern web browser (Chrome, Firefox, Edge)

### 1. Install Dependencies

```bash
# Navigate to project directory
cd pcb_defect_detection

# Install required packages
pip install -r requirements.txt
```

**Required packages:**
- `streamlit >= 1.28.0` - Web framework
- `tensorflow >= 2.10.0` - Deep learning
- `opencv-python >= 4.5.0` - Image processing
- `numpy >= 1.21.0` - Numerical operations
- `Pillow >= 8.0.0` - Image handling

### 2. Launch the Web Application

```bash
# From pcb_defect_detection directory
streamlit run app.py
```

Or using the full path:
```bash
python -m streamlit run D:\PCB_DEFECT_DETECTION\pcb_defect_detection\app.py
```

The application will automatically open in your browser at:
- **Local:** `http://localhost:8502`
- **Network:** `http://192.168.x.x:8502`

### 3. Verify Backend Setup

```bash
# Test backend components
cd Milestone_3
python test_backend.py
```

Expected output:
```
✅ All imports successful
✅ Configuration loaded
✅ Backend modules accessible
✅ Model path configured
✅ All checks passed!
```

---

## 🎨 User Interface Overview

### 1. Main Dashboard
![Main Dashboard](screenshots/Screenshot%202026-01-07%20145659.png)

**Features:**
- Clean, intuitive interface with sidebar controls
- Real-time image preview
- Model selection dropdown
- Configurable detection parameters

### 2. Image Upload Interface
![Upload Interface](screenshots/Screenshot%202026-01-07%20145745.png)

**Capabilities:**
- **Template Image Upload**: Drag-and-drop or browse for defect-free PCB reference
- **Test Image Upload**: Upload PCB image to analyze for defects
- Supported formats: JPG, JPEG, PNG
- Real-time image preview with dimensions
- Instant validation and error handling

### 3. Detection Results - Main View
![Detection Results](screenshots/Screenshot%202026-01-07%20150837.png)

**Display Elements:**
- **Original vs Annotated**: Side-by-side comparison
- **Bounding Boxes**: Visual highlighting of detected defects
- **Classification Labels**: Defect type displayed on each box
- **Confidence Scores**: Prediction confidence (0.00 - 1.00)
- **Color Coding**: Different colors for different defect types

### 4. Detection Pipeline Visualization
![Pipeline Steps](screenshots/Screenshot%202026-01-07%20151022.png)

**Processing Steps:**
1. **Difference Image**: Template subtraction showing anomalies
2. **Threshold Mask**: Binary mask highlighting significant differences
3. **Cleaned Mask**: Morphologically processed mask (noise removed)
4. **Contour Detection**: Identified defect regions
5. **ROI Extraction**: Individual defect regions extracted

### 5. Detailed Results & Statistics
![Results and Statistics](screenshots/Screenshot%202026-01-07%20151046.png)

**Comprehensive Analysis:**
- **Defect Count**: Total number of defects detected
- **Classification Breakdown**: Count per defect type
- **Confidence Distribution**: Statistical analysis of predictions
- **ROI Grid View**: All extracted defect regions displayed
- **Export Options**: Download annotated images and data

---

## 📋 Key Features

### 🎯 Frontend (app.py)

#### Image Upload & Preview
```python
✅ Drag-and-drop file upload
✅ Multiple format support (JPG, PNG, JPEG)
✅ Real-time image preview
✅ Automatic image validation
✅ File size and dimension display
```

#### Interactive Visualization
```python
✅ Side-by-side image comparison
✅ Annotated defect bounding boxes
✅ Color-coded classification labels
✅ Confidence score overlays
✅ Zoom and pan capabilities
```

#### Multi-Tab Results Interface
```python
✅ Tab 1: Results - Annotated output image
✅ Tab 2: Detection Steps - Pipeline visualization
✅ Tab 3: ROIs - Grid view of defect regions
✅ Tab 4: Statistics - Metrics and analysis
```

#### Configuration Controls
```python
✅ Model selection dropdown
✅ Minimum defect area slider (10-500 pixels)
✅ Noise reduction toggle
✅ Real-time parameter updates
```

#### Export & Download
```python
✅ Download annotated images
✅ Export detection data (JSON)
✅ Save individual ROIs
✅ Batch export functionality
```

---

### ⚙️ Backend (backend_inference.py)

#### DefectDetector Class
```python
class DefectDetector:
    """Complete inference pipeline for PCB defect detection"""
    
    Methods:
    • load_model()           - Load trained CNN model
    • detect_defects()       - Template-based defect detection
    • classify_defects()     - CNN-based classification
    • process_image_pair()   - End-to-end processing
    • annotate_image()       - Add bounding boxes & labels
    • batch_process()        - Process multiple images
```

#### Detection Pipeline
```python
1. Image Loading & Preprocessing
   └─ Grayscale conversion, alignment, normalization

2. Defect Detection (Template Subtraction)
   ├─ Compute difference image
   ├─ Apply adaptive thresholding
   ├─ Morphological operations (noise removal)
   └─ Contour detection & filtering

3. ROI Extraction
   └─ Extract bounding boxes and defect regions

4. Defect Classification (CNN)
   ├─ Resize ROIs to model input size (64×64)
   ├─ Normalize pixel values
   ├─ Run inference with trained model
   └─ Get predictions with confidence scores

5. Result Generation
   └─ Annotate images, compile statistics
```

#### Key Functions
```python
• get_available_models()      - Scan for trained models
• load_model_if_available()   - Smart model loading
• process_and_predict()       - Main entry point for UI
• batch_process_directory()   - Batch inference
• load_images()               - Image loading utility
```

---

## 🔧 Configuration (config.py)

```python
# Detection Parameters
MIN_DEFECT_AREA = 50              # Minimum defect size (pixels)
KERNEL_SIZE = 5                   # Morphological kernel size
THRESHOLD_VALUE = 30              # Binary threshold

# Model Configuration
MODEL_INPUT_SIZE = (64, 64)       # CNN input dimensions
BATCH_SIZE = 32                   # Batch processing size

# Defect Classes (from Milestone 2)
DEFECT_CLASSES = [
    'Missing_hole',
    'Mouse_bite', 
    'Open_circuit',
    'Short',
    'Spur',
    'Spurious_copper'
]

# Color Mapping for Visualization
DEFECT_COLORS = {
    'Missing_hole': (255, 0, 0),      # Red
    'Mouse_bite': (0, 255, 0),        # Green
    'Open_circuit': (0, 0, 255),      # Blue
    'Short': (255, 255, 0),           # Yellow
    'Spur': (255, 0, 255),            # Magenta
    'Spurious_copper': (0, 255, 255)  # Cyan
}
```

---

## 📊 Usage Examples

### Example 1: Basic Detection

```python
# Upload template and test images via web UI
# Configure parameters in sidebar
# Click "Detect Defects"
# View results in Results tab
```

**Expected Output:**
- Annotated image with bounding boxes
- Classification labels for each defect
- Confidence scores displayed
- Processing time shown

### Example 2: Pipeline Analysis

```python
# After detection, navigate to "Detection Steps" tab
# View each processing stage:
#   1. Difference image
#   2. Threshold mask
#   3. Cleaned mask
#   4. Contour visualization
```

**Use Case:** Understanding the detection algorithm, debugging issues

### Example 3: Statistical Analysis

```python
# Navigate to "Statistics" tab
# Review:
#   • Total defects detected
#   • Defects per class
#   • Average confidence
#   • Confidence distribution
```

**Use Case:** Quality control, batch analysis reporting

### Example 4: Programmatic Usage

```python
from Milestone_3.backend_inference import process_and_predict

# Process single image pair
results = process_and_predict(
    template_path='path/to/template.jpg',
    test_path='path/to/test.jpg',
    model_name='pcb_defect_model.keras',
    min_area=50
)

# Access results
print(f"Defects found: {results['num_defects']}")
print(f"Classifications: {results['labels']}")
print(f"Confidences: {results['confidences']}")
```

---

## 🎓 Technical Implementation Details

### Image Processing Pipeline

**1. Template Alignment**
```python
# Ensure template and test images are aligned
# Handle size mismatches
# Apply grayscale conversion
```

**2. Difference Detection**
```python
# Pixel-wise subtraction: |template - test|
# Handles illumination variations
# Robust to minor alignment errors
```

**3. Adaptive Thresholding**
```python
# Convert difference to binary mask
# Adaptive method handles varying illumination
# Threshold value = 30 (configurable)
```

**4. Morphological Processing**
```python
# Remove noise (opening operation)
# Fill gaps (closing operation)
# Kernel size = 5×5 (configurable)
```

**5. Contour Analysis**
```python
# Extract connected components
# Filter by area (min_area threshold)
# Generate bounding boxes
```

### CNN Classification

**Model Architecture** (from Milestone 2):
```
Input: 64×64×1 grayscale image
├─ EfficientNetV2B2 Backbone (transfer learning)
├─ Global Average Pooling
├─ Dense(128, ReLU)
├─ Dropout(0.5)
└─ Dense(6, Softmax) → 6 defect classes
```

**Preprocessing:**
```python
1. Resize ROI to 64×64
2. Normalize: pixel_value / 255.0
3. Add channel dimension: (64, 64, 1)
4. Add batch dimension: (1, 64, 64, 1)
```

**Inference:**
```python
predictions = model.predict(roi_batch)
class_idx = np.argmax(predictions[0])
confidence = predictions[0][class_idx]
label = DEFECT_CLASSES[class_idx]
```

---

## 🧪 Testing & Validation

### Backend Testing

```bash
cd Milestone_3
python test_backend.py
```

**Tests Performed:**
- ✅ Module imports
- ✅ Configuration loading
- ✅ Path validation
- ✅ Function accessibility
- ✅ Model path verification

### Frontend Testing

```bash
# Launch app
streamlit run app.py

# Manual testing checklist:
□ Upload template image
□ Upload test image
□ Adjust parameters
□ Run detection
□ Verify results display
□ Check all tabs
□ Test download features
□ Verify model selection
```

### Integration Testing

```python
# Test complete pipeline
from Milestone_3.backend_inference import DefectDetector

detector = DefectDetector()
detector.load_model('path/to/model.keras')

result = detector.process_image_pair(
    template_path='test_template.jpg',
    test_path='test_defect.jpg'
)

assert result['success'] == True
assert result['num_defects'] > 0
assert len(result['labels']) == result['num_defects']
```

---

## 📈 Performance Metrics

### Processing Speed
- **Image Loading**: ~50ms per image
- **Defect Detection**: ~200-500ms (depends on image size)
- **CNN Classification**: ~50-100ms per defect
- **Total Pipeline**: ~1-2 seconds for typical PCB

### Model Performance (from Milestone 2)
- **Training Accuracy**: 99%+
- **Validation Accuracy**: 95%+
- **Test Accuracy**: 94%+
- **Inference Time**: ~50ms per ROI

### System Requirements
- **Minimum RAM**: 4GB
- **Recommended RAM**: 8GB+
- **Storage**: ~500MB (with model)
- **GPU**: Optional (CPU inference supported)

---

## 🔍 Troubleshooting

### Issue: Model Not Found

**Error:** "No trained models found. Only detection will be available."

**Solution:**
```bash
# Verify model path
ls pcb_defect_detection/output/models/

# Should contain: pcb_defect_model.keras

# If missing, train model first:
python train_classifier.py
```

### Issue: Import Errors

**Error:** `ModuleNotFoundError: No module named 'streamlit'`

**Solution:**
```bash
# Reinstall dependencies
pip install -r requirements.txt

# Or install individually
pip install streamlit tensorflow opencv-python
```

### Issue: Empty ROI Error

**Error:** "ValueError: cannot write empty image as JPEG"

**Solution:**
- This has been fixed in the latest version
- Validation added to filter out empty ROIs
- Update to latest code if error persists

### Issue: Port Already in Use

**Error:** "Address already in use"

**Solution:**
```bash
# Kill existing Streamlit process
# Windows:
taskkill /F /IM streamlit.exe

# Or use different port:
streamlit run app.py --server.port 8503
```

---

## 🚀 Advanced Usage

### Batch Processing via API

```python
from Milestone_3.backend_inference import batch_process_directory

results = batch_process_directory(
    templates_dir='path/to/templates',
    test_dir='path/to/tests',
    output_dir='path/to/output',
    model_name='pcb_defect_model.keras'
)

print(f"Processed: {results['total_processed']}")
print(f"Successful: {results['successful']}")
print(f"Total defects: {results['total_defects']}")
```

### Custom Model Integration

```python
# Train your own model
python train_classifier.py --epochs 50 --batch_size 32

# Model saved to: output/models/pcb_defect_model.keras

# Will automatically appear in web UI dropdown
```

### API Integration

```python
# Use backend as REST API (example with Flask)
from flask import Flask, request, jsonify
from Milestone_3.backend_inference import process_and_predict

app = Flask(__name__)

@app.route('/detect', methods=['POST'])
def detect():
    template = request.files['template']
    test = request.files['test']
    
    # Save temporarily
    template.save('temp_template.jpg')
    test.save('temp_test.jpg')
    
    # Process
    results = process_and_predict(
        'temp_template.jpg',
        'temp_test.jpg',
        model_name='pcb_defect_model.keras'
    )
    
    return jsonify(results)
```

---

## 📚 Additional Resources

### Documentation
- **[COMPLETE_PROJECT_GUIDE.md](../COMPLETE_PROJECT_GUIDE.md)** - Comprehensive project documentation covering all milestones
- **[Main Project README](../pcb_defect_detection/README.md)** - Application documentation
- **This README** - Milestone 3 specific implementation details

### Related Milestones
- **Milestone 1**: Image processing and defect detection algorithms
- **Milestone 2**: CNN model training and classification
- **Milestone 3**: Web application and integration (current)

### External Resources
- [Streamlit Documentation](https://docs.streamlit.io/) - Web framework
- [TensorFlow Guide](https://www.tensorflow.org/guide) - Deep learning
- [OpenCV Tutorials](https://docs.opencv.org/master/d9/df8/tutorial_root.html) - Computer vision
- [GitHub Repository](https://github.com/PCB-Defect-Detection-and-Classification/rochan_shah) - Source code

---

## 🎯 Learning Outcomes

By completing Milestone 3, you have:

✅ **Frontend Development**
- Built responsive web interface with Streamlit
- Implemented file upload and validation
- Created interactive visualizations
- Designed multi-tab result displays

✅ **Backend Integration**
- Modularized inference pipeline
- Integrated image processing and ML model
- Optimized for low-latency inference
- Implemented batch processing

✅ **Full-Stack Integration**
- Connected frontend to backend seamlessly
- Handled data flow between components
- Implemented error handling
- Created production-ready application

✅ **Software Engineering**
- Structured modular codebase
- Wrote comprehensive documentation
- Implemented testing suite
- Applied best practices

---

## 🎉 Conclusion

Milestone 3 successfully delivers a **complete, production-ready web application** for PCB defect detection and classification. The system combines:

- **Robust detection** using template subtraction
- **Accurate classification** using trained CNN model
- **Intuitive interface** for easy interaction
- **Comprehensive visualization** for analysis
- **Modular architecture** for maintainability

The application is ready for:
- ✅ Educational demonstrations
- ✅ Quality control workflows
- ✅ Research and development
- ✅ Production integration (with additional hardening)

---

## 👥 Credits

**Project:** PCB Defect Detection System  
**Milestone 3:** Web Application & Integration  
**Technologies:** Python, Streamlit, TensorFlow, OpenCV, NumPy  
**Date:** January 2026

---

## 📝 License

This project is created for educational purposes as part of a machine learning course curriculum.

---

**For questions or issues, please refer to the troubleshooting section or check the additional documentation files.**

**Happy Detecting! 🔬✨**
