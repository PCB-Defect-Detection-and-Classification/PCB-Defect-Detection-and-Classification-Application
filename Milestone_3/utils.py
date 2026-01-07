"""
Milestone 3 Utility Functions
Helper functions for web application and backend
"""

import cv2
import numpy as np
from typing import Tuple, List, Optional
import os
from pathlib import Path
import base64
from io import BytesIO
from PIL import Image

def encode_image_to_base64(image: np.ndarray) -> str:
    """
    Encode OpenCV image to base64 string for web display
    
    Args:
        image: OpenCV image (BGR or grayscale)
        
    Returns:
        Base64 encoded string
    """
    # Convert to RGB if BGR
    if len(image.shape) == 3:
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    else:
        image_rgb = image
    
    # Convert to PIL Image
    pil_image = Image.fromarray(image_rgb)
    
    # Encode to base64
    buffer = BytesIO()
    pil_image.save(buffer, format="PNG")
    img_str = base64.b64encode(buffer.getvalue()).decode()
    
    return f"data:image/png;base64,{img_str}"

def decode_base64_to_image(base64_string: str) -> np.ndarray:
    """
    Decode base64 string to OpenCV image
    
    Args:
        base64_string: Base64 encoded image string
        
    Returns:
        OpenCV image (BGR)
    """
    # Remove data URL prefix if present
    if ',' in base64_string:
        base64_string = base64_string.split(',')[1]
    
    # Decode
    img_data = base64.b64decode(base64_string)
    nparr = np.frombuffer(img_data, np.uint8)
    image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
    
    return image

def resize_image(
    image: np.ndarray,
    max_width: int = 800,
    max_height: int = 600
) -> np.ndarray:
    """
    Resize image while maintaining aspect ratio
    
    Args:
        image: Input image
        max_width: Maximum width
        max_height: Maximum height
        
    Returns:
        Resized image
    """
    h, w = image.shape[:2]
    
    # Calculate scaling factor
    scale = min(max_width / w, max_height / h, 1.0)
    
    if scale < 1.0:
        new_w = int(w * scale)
        new_h = int(h * scale)
        return cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    
    return image

def validate_image(image_path: str) -> Tuple[bool, str]:
    """
    Validate image file
    
    Args:
        image_path: Path to image file
        
    Returns:
        (is_valid, message)
    """
    if not os.path.exists(image_path):
        return False, "File does not exist"
    
    try:
        image = cv2.imread(image_path)
        if image is None:
            return False, "Could not read image file"
        
        h, w = image.shape[:2]
        if h < 10 or w < 10:
            return False, "Image too small"
        
        return True, "Valid image"
        
    except Exception as e:
        return False, f"Error: {str(e)}"

def create_thumbnail(
    image: np.ndarray,
    size: Tuple[int, int] = (150, 150)
) -> np.ndarray:
    """
    Create thumbnail of image
    
    Args:
        image: Input image
        size: Thumbnail size (width, height)
        
    Returns:
        Thumbnail image
    """
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)

def calculate_iou(
    box1: Tuple[int, int, int, int],
    box2: Tuple[int, int, int, int]
) -> float:
    """
    Calculate Intersection over Union (IoU) of two bounding boxes
    
    Args:
        box1: (x, y, w, h)
        box2: (x, y, w, h)
        
    Returns:
        IoU score
    """
    x1, y1, w1, h1 = box1
    x2, y2, w2, h2 = box2
    
    # Convert to (x1, y1, x2, y2) format
    box1_x2, box1_y2 = x1 + w1, y1 + h1
    box2_x2, box2_y2 = x2 + w2, y2 + h2
    
    # Calculate intersection
    inter_x1 = max(x1, x2)
    inter_y1 = max(y1, y2)
    inter_x2 = min(box1_x2, box2_x2)
    inter_y2 = min(box1_y2, box2_y2)
    
    if inter_x2 < inter_x1 or inter_y2 < inter_y1:
        return 0.0
    
    inter_area = (inter_x2 - inter_x1) * (inter_y2 - inter_y1)
    
    # Calculate union
    box1_area = w1 * h1
    box2_area = w2 * h2
    union_area = box1_area + box2_area - inter_area
    
    return inter_area / union_area if union_area > 0 else 0.0

def filter_overlapping_boxes(
    boxes: List[Tuple[int, int, int, int]],
    iou_threshold: float = 0.5
) -> List[int]:
    """
    Filter overlapping bounding boxes using NMS-like approach
    
    Args:
        boxes: List of bounding boxes
        iou_threshold: IoU threshold for overlap
        
    Returns:
        Indices of boxes to keep
    """
    if not boxes:
        return []
    
    # Calculate areas
    areas = [(w * h) for x, y, w, h in boxes]
    
    # Sort by area (descending)
    indices = sorted(range(len(boxes)), key=lambda i: areas[i], reverse=True)
    
    keep = []
    while indices:
        current = indices.pop(0)
        keep.append(current)
        
        # Remove boxes with high IoU
        indices = [
            i for i in indices
            if calculate_iou(boxes[current], boxes[i]) < iou_threshold
        ]
    
    return sorted(keep)

def format_time(seconds: float) -> str:
    """
    Format time in seconds to human-readable string
    
    Args:
        seconds: Time in seconds
        
    Returns:
        Formatted time string
    """
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    elif seconds < 60:
        return f"{seconds:.2f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m {secs:.1f}s"

def format_size(bytes_size: int) -> str:
    """
    Format file size in bytes to human-readable string
    
    Args:
        bytes_size: Size in bytes
        
    Returns:
        Formatted size string
    """
    for unit in ['B', 'KB', 'MB', 'GB']:
        if bytes_size < 1024.0:
            return f"{bytes_size:.1f} {unit}"
        bytes_size /= 1024.0
    return f"{bytes_size:.1f} TB"

def create_comparison_grid(
    images: List[np.ndarray],
    titles: Optional[List[str]] = None,
    grid_size: Optional[Tuple[int, int]] = None
) -> np.ndarray:
    """
    Create a grid of images for comparison
    
    Args:
        images: List of images
        titles: Optional titles for each image
        grid_size: Optional (rows, cols). Auto-calculated if None
        
    Returns:
        Grid image
    """
    if not images:
        return np.zeros((100, 100, 3), dtype=np.uint8)
    
    n_images = len(images)
    
    # Auto-calculate grid size
    if grid_size is None:
        cols = int(np.ceil(np.sqrt(n_images)))
        rows = int(np.ceil(n_images / cols))
    else:
        rows, cols = grid_size
    
    # Ensure all images are same size and color format
    h, w = images[0].shape[:2]
    
    processed_images = []
    for img in images:
        # Resize to match first image
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        
        # Convert to BGR if grayscale
        if len(img.shape) == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        
        processed_images.append(img)
    
    # Create grid
    grid_rows = []
    for i in range(rows):
        row_images = []
        for j in range(cols):
            idx = i * cols + j
            if idx < n_images:
                img = processed_images[idx].copy()
                
                # Add title if provided
                if titles and idx < len(titles):
                    cv2.putText(
                        img,
                        titles[idx],
                        (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.7,
                        (255, 255, 255),
                        2
                    )
                
                row_images.append(img)
            else:
                # Empty cell
                row_images.append(np.zeros((h, w, 3), dtype=np.uint8))
        
        grid_rows.append(np.hstack(row_images))
    
    grid = np.vstack(grid_rows)
    return grid

def save_results_json(results: dict, output_path: str):
    """
    Save processing results to JSON file
    
    Args:
        results: Results dictionary
        output_path: Output file path
    """
    import json
    
    # Convert numpy types to native Python types
    def convert_types(obj):
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, dict):
            return {k: convert_types(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_types(item) for item in obj]
        return obj
    
    results_converted = convert_types(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_converted, f, indent=2)

def load_results_json(input_path: str) -> dict:
    """
    Load processing results from JSON file
    
    Args:
        input_path: Input file path
        
    Returns:
        Results dictionary
    """
    import json
    
    with open(input_path, 'r') as f:
        results = json.load(f)
    
    return results

def get_system_info() -> dict:
    """
    Get system information for diagnostics
    
    Returns:
        System info dictionary
    """
    import platform
    import psutil
    
    info = {
        'platform': platform.system(),
        'platform_version': platform.version(),
        'python_version': platform.python_version(),
        'opencv_version': cv2.__version__,
        'cpu_count': os.cpu_count(),
        'memory_total_gb': psutil.virtual_memory().total / (1024**3),
        'memory_available_gb': psutil.virtual_memory().available / (1024**3)
    }
    
    try:
        import tensorflow as tf
        info['tensorflow_version'] = tf.__version__
        info['tensorflow_gpu'] = len(tf.config.list_physical_devices('GPU')) > 0
    except:
        info['tensorflow_version'] = 'Not installed'
        info['tensorflow_gpu'] = False
    
    return info

if __name__ == "__main__":
    # Test utilities
    print("Milestone 3 Utilities Test")
    print("=" * 50)
    
    # Test system info
    info = get_system_info()
    print("\nSystem Information:")
    for key, value in info.items():
        print(f"  {key}: {value}")
    
    print("\n✅ Utilities module ready!")
