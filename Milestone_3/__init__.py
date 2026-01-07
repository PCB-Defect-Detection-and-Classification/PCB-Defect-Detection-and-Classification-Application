"""
Milestone 3 - Module 5 & 6 Package
Web UI and Backend Integration for PCB Defect Detection
"""

from .backend_inference import (
    DefectDetector,
    process_and_predict,
    get_available_models,
    load_model_if_available,
    batch_process_directory
)

from .config import (
    MODEL_INPUT_SIZE,
    MIN_DEFECT_AREA,
    DEFECT_CLASSES,
    MODELS_DIR,
    RESULTS_DIR
)

from .utils import (
    encode_image_to_base64,
    resize_image,
    validate_image,
    create_thumbnail,
    format_time,
    format_size
)

__version__ = "1.0.0"
__author__ = "PCB Defect Detection Team"

__all__ = [
    # Backend
    'DefectDetector',
    'process_and_predict',
    'get_available_models',
    'load_model_if_available',
    'batch_process_directory',
    
    # Config
    'MODEL_INPUT_SIZE',
    'MIN_DEFECT_AREA',
    'DEFECT_CLASSES',
    'MODELS_DIR',
    'RESULTS_DIR',
    
    # Utils
    'encode_image_to_base64',
    'resize_image',
    'validate_image',
    'create_thumbnail',
    'format_time',
    'format_size'
]
