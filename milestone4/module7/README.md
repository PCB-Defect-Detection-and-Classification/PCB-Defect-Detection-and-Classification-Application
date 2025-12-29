# Module 5: Web Dashboard

## Overview

Module 5 features a web-based dashboard built with Flask, providing a user-friendly interface for the PCB defect detection and classification system. It allows users to upload images, visualize detection results (bounding boxes and contours), and see real-time classification for each detected defect.

## Features

✅ **Interactive Upload** - Simple drag-and-drop or file selection for PCB images  
✅ **Visual Feedback** - Real-time processing with progress indicators  
✅ **Result Visualization** - Displays detections overlaid on the original image  
✅ **Detailed Breakdown** - List of all detected defects with their specific types and confidence scores  
✅ **Modern UI** - "Cyber-Minimalist" aesthetic with neon accents and dark mode

## File Structure

- [app.py](file:///c:/Users/dheer/Desktop/infosys/milestone3/module5/app.py) - Flask backend server handling routing and processing requests
- [templates/](file:///c:/Users/dheer/Desktop/infosys/milestone3/module5/templates/) - HTML templates for the web interface
- [static/](file:///c:/Users/dheer/Desktop/infosys/milestone3/module5/static/) - CSS, JavaScript, and asset files for the frontend

## Usage

### Prerequisites

- Python with Flask and OpenCV installed
- Trained model checkpoint and weight files accessible to `app.py`

### Running the Dashboard

```bash
cd milestone3/module5
python app.py
```

By default, the dashboard will be available at `http://127.0.0.1:5000`.

## How it Works

1. **User Upload**: User selects a PCB image via the web interface.
2. **Backend Processing**: `app.py` receives the image and passes it to the integrated pipeline.
3. **Detection & Classification**: The system identifies defects and classifies them.
4. **Display**: The results (annotated image and defect table) are rendered back to the user.

## Next Steps

Module 5 provides the final user-facing layer. For end-to-end command-line processing, refer to [Module 6: Pipeline Integration](file:///c:/Users/dheer/Desktop/infosys/milestone3/module6/README.md).
