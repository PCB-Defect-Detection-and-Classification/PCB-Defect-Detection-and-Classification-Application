# User Guide: PCB Defect Inspection Dashboard

## 1. Getting Started

### Prerequisites
- Python 3.x installed.
- Required libraries: `flask`, `torch`, `opencv-python`, `numpy`, `torchvision`.

### Launching the Application
1. Navigate to the module directory:
   ```bash
   cd milestone4/module7
   ```
2. Start the server:
   ```bash
   python app.py
   ```
3. Open your browser and go to: `http://127.0.0.1:5000`

## 2. Using the Dashboard

### Step 1: Upload Images
- **Template Image**: Click the "Upload Template" box and select a pristine reference PCB image.
- **Test Image**: Click the "Upload Test" box and select the PCB image you want to inspect.
- *Note*: Both images should be of the same PCB type.

### Step 2: Run Analysis
- Once both images are uploaded, the **"Start Detection"** button will become active.
- Click it to begin the inspection process.
- A loading animation will appear while the AI processes the images.

### Step 3: View Results
- **Visual Output**: The dashboard will display the test image with red bounding boxes around detected defects.
- **Defect List**: A table below the images will list each detected defect, its type (e.g., Short, Spur), and the AI's confidence level.

## 3. Exporting Results

After the analysis is complete:
1. Scroll down to the results section.
2. Click the **"Export Results (ZIP)"** button.
3. A ZIP file will handle containing:
   - `annotated_result.jpg`: The image with visual defect markers.
   - `prediction_log.csv`: A spreadsheet containing the detailed defect list.

## 4. Troubleshooting

- **"Invalid Image Format"**: Ensure you are uploading JPG or PNG files.
- **No Defects Detected**: Try adjusting the lighting of your test image or ensure it roughly matches the template's orientation.
