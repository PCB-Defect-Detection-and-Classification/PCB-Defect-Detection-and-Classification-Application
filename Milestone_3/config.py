"""
Milestone 3 Configuration
Settings for web application and backend pipeline
"""

import os
from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"
OUTPUT_DIR = PROJECT_ROOT / "output"
MODELS_DIR = OUTPUT_DIR / "models"
RESULTS_DIR = OUTPUT_DIR / "results"
MASKS_DIR = OUTPUT_DIR / "masks"
CROPPED_DIR = OUTPUT_DIR / "cropped"

# Create directories if they don't exist
for dir_path in [DATA_DIR, OUTPUT_DIR, MODELS_DIR, RESULTS_DIR, MASKS_DIR, CROPPED_DIR]:
    dir_path.mkdir(parents=True, exist_ok=True)

# Model settings
MODEL_INPUT_SIZE = (64, 64)  # Input size for CNN models
MODEL_CHANNELS = 1  # Grayscale images
NUM_CLASSES = 6  # Number of defect classes

# Defect classes
DEFECT_CLASSES = [
    'missing_hole',
    'mouse_bite',
    'open_circuit',
    'short',
    'spur',
    'spurious_copper'
]

# Detection parameters
MIN_DEFECT_AREA = 50  # Minimum contour area (pixels)
MORPH_KERNEL_SIZE = (3, 3)  # Morphological operation kernel
THRESHOLD_METHOD = 'otsu'  # 'otsu' or 'fixed'
FIXED_THRESHOLD = 127  # Used if method is 'fixed'

# UI settings
STREAMLIT_THEME = {
    'primaryColor': '#1f77b4',
    'backgroundColor': '#ffffff',
    'secondaryBackgroundColor': '#f0f2f6',
    'textColor': '#262730',
    'font': 'sans serif'
}

# Allowed file extensions
ALLOWED_EXTENSIONS = ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']

# Processing settings
BATCH_SIZE = 32  # For batch processing
MAX_UPLOAD_SIZE_MB = 10  # Maximum file upload size

# Visualization settings
BBOX_COLOR = (0, 255, 0)  # Green for bounding boxes
BBOX_THICKNESS = 2
FONT_SCALE = 0.6
FONT_THICKNESS = 2

# Logging
LOG_LEVEL = 'INFO'
LOG_FORMAT = '%(asctime)s - %(name)s - %(levelname)s - %(message)s'

# Model training history (if available)
TRAINING_HISTORY_PATH = MODELS_DIR / "training_history.json"
CLASS_NAMES_PATH = MODELS_DIR / "class_names.json"

# Export paths
def get_export_path(filename: str, subdir: str = "results") -> Path:
    """Get full path for export file"""
    export_dir = OUTPUT_DIR / subdir
    export_dir.mkdir(parents=True, exist_ok=True)
    return export_dir / filename

def get_model_path(model_name: str = "pcb_defect_classifier.h5") -> Path:
    """Get full path for model file"""
    return MODELS_DIR / model_name

# Configuration validation
def validate_config():
    """Validate configuration settings"""
    errors = []
    
    if MIN_DEFECT_AREA < 0:
        errors.append("MIN_DEFECT_AREA must be non-negative")
    
    if MODEL_INPUT_SIZE[0] <= 0 or MODEL_INPUT_SIZE[1] <= 0:
        errors.append("MODEL_INPUT_SIZE must be positive")
    
    if NUM_CLASSES != len(DEFECT_CLASSES):
        errors.append(f"NUM_CLASSES ({NUM_CLASSES}) must match DEFECT_CLASSES length ({len(DEFECT_CLASSES)})")
    
    if errors:
        raise ValueError(f"Configuration errors: {', '.join(errors)}")
    
    return True

# Run validation on import
validate_config()
