"""
Milestone 3: Web Application for PCB Defect Detection
Module 5: Frontend UI with Streamlit
Module 6: Backend Pipeline Integration

This Streamlit application provides:
- Image upload interface for template and test images
- Real-time defect detection and visualization
- Bounding box display with defect classification
- Downloadable results
"""

import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
import sys
from pathlib import Path
import tempfile
import time

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))
sys.path.insert(0, str(Path(__file__).parent))

from Milestone_3.backend_inference import (
    process_and_predict,
    load_model_if_available,
    get_available_models
)
from src.processing import load_images, subtract_and_threshold
from src.extraction import extract_roi
from src.utils import parse_filename

# Page configuration
st.set_page_config(
    page_title="PCB Defect Detection System",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 1rem;
    }
    .sub-header {
        font-size: 1.2rem;
        color: #555;
        text-align: center;
        margin-bottom: 2rem;
    }
    .stButton>button {
        width: 100%;
        background-color: #1f77b4;
        color: white;
        border-radius: 5px;
        padding: 0.5rem;
        font-weight: bold;
    }
    .upload-box {
        border: 2px dashed #1f77b4;
        border-radius: 5px;
        padding: 1rem;
        text-align: center;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 5px;
        margin: 0.5rem 0;
    }
    </style>
""", unsafe_allow_html=True)

def save_uploaded_file(uploaded_file):
    """Save uploaded file to temporary location"""
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=f"_{uploaded_file.name}") as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            return tmp_file.name
    except Exception as e:
        st.error(f"Error saving file: {e}")
        return None

def display_image_with_boxes(image, boxes, labels=None, confidences=None):
    """Display image with bounding boxes and labels"""
    img_display = image.copy()
    
    # Convert grayscale to BGR if needed
    if len(img_display.shape) == 2:
        img_display = cv2.cvtColor(img_display, cv2.COLOR_GRAY2BGR)
    
    for idx, (x, y, w, h) in enumerate(boxes):
        # Draw bounding box
        cv2.rectangle(img_display, (x, y), (x + w, y + h), (0, 255, 0), 2)
        
        # Prepare label text
        if labels is not None and idx < len(labels):
            label_text = f"{labels[idx]}"
            if confidences is not None and idx < len(confidences):
                label_text += f" ({confidences[idx]:.2f})"
        else:
            label_text = f"Defect {idx + 1}"
        
        # Draw label background
        (text_width, text_height), baseline = cv2.getTextSize(
            label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2
        )
        cv2.rectangle(
            img_display,
            (x, y - text_height - 10),
            (x + text_width, y),
            (0, 255, 0),
            -1
        )
        
        # Draw label text
        cv2.putText(
            img_display,
            label_text,
            (x, y - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 0),
            2
        )
    
    return img_display

def main():
    # Header
    st.markdown('<h1 class="main-header">🔍 PCB Defect Detection System</h1>', unsafe_allow_html=True)
    st.markdown('<p class="sub-header">Upload template and test images to detect and classify PCB defects</p>', unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.header("⚙️ Configuration")
        
        # Model selection
        available_models = get_available_models()
        if available_models:
            model_choice = st.selectbox(
                "Select Classification Model",
                options=["None (Detection Only)"] + available_models,
                help="Choose a trained model for defect classification"
            )
            use_model = model_choice != "None (Detection Only)"
        else:
            st.warning("No trained models found. Only detection will be available.")
            use_model = False
            model_choice = None
        
        st.divider()
        
        # Processing parameters
        st.subheader("Detection Parameters")
        min_defect_area = st.slider(
            "Minimum Defect Area (pixels)",
            min_value=10,
            max_value=500,
            value=50,
            step=10,
            help="Smaller values detect more defects but may include noise"
        )
        
        morphology_kernel = st.slider(
            "Noise Reduction",
            min_value=1,
            max_value=7,
            value=3,
            step=2,
            help="Larger values remove more noise but may miss small defects"
        )
        
        st.divider()
        
        # System info
        st.subheader("📊 System Info")
        st.info(f"**Project Root:** {project_root.name}")
        st.info(f"**Models Available:** {len(available_models)}")
    
    # Main content area
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📤 Upload Template Image")
        st.markdown('<div class="upload-box">', unsafe_allow_html=True)
        template_file = st.file_uploader(
            "Upload template (reference) PCB image",
            type=["jpg", "jpeg", "png"],
            key="template",
            help="Upload a defect-free PCB image as reference"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if template_file:
            template_image = Image.open(template_file)
            st.image(template_image, caption="Template Image", use_container_width=True)
    
    with col2:
        st.subheader("📤 Upload Test Image")
        st.markdown('<div class="upload-box">', unsafe_allow_html=True)
        test_file = st.file_uploader(
            "Upload test PCB image for defect detection",
            type=["jpg", "jpeg", "png"],
            key="test",
            help="Upload a PCB image to check for defects"
        )
        st.markdown('</div>', unsafe_allow_html=True)
        
        if test_file:
            test_image = Image.open(test_file)
            st.image(test_image, caption="Test Image", use_container_width=True)
    
    st.divider()
    
    # Process button
    if st.button("🚀 Detect Defects", type="primary"):
        if template_file and test_file:
            with st.spinner("Processing images..."):
                # Progress bar
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                try:
                    # Save uploaded files
                    status_text.text("📁 Saving uploaded files...")
                    progress_bar.progress(10)
                    
                    template_path = save_uploaded_file(template_file)
                    test_path = save_uploaded_file(test_file)
                    
                    if not template_path or not test_path:
                        st.error("Failed to save uploaded files")
                        return
                    
                    # Process images
                    status_text.text("🔄 Processing images...")
                    progress_bar.progress(30)
                    time.sleep(0.5)
                    
                    # Load images
                    template_img = cv2.imread(template_path, 0)
                    test_img = cv2.imread(test_path, 0)
                    
                    if template_img is None or test_img is None:
                        st.error("Failed to load images")
                        return
                    
                    # Perform detection
                    status_text.text("🔍 Detecting defects...")
                    progress_bar.progress(50)
                    
                    # Image subtraction and thresholding
                    diff, thresh, clean = subtract_and_threshold(template_img, test_img)
                    
                    # Extract defects with custom parameters
                    status_text.text("📦 Extracting defect regions...")
                    progress_bar.progress(70)
                    
                    contours, _ = cv2.findContours(
                        clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
                    )
                    
                    boxes = []
                    rois = []
                    
                    for cnt in contours:
                        area = cv2.contourArea(cnt)
                        if area >= min_defect_area:
                            x, y, w, h = cv2.boundingRect(cnt)
                            boxes.append((x, y, w, h))
                            roi = test_img[y:y+h, x:x+w]
                            rois.append(roi)
                    
                    # Classification if model is selected
                    predictions = []
                    confidences = []
                    
                    if use_model and rois:
                        status_text.text("🤖 Classifying defects...")
                        progress_bar.progress(85)
                        
                        results = process_and_predict(
                            template_path,
                            test_path,
                            model_choice if use_model else None,
                            min_area=min_defect_area
                        )
                        
                        if results and 'predictions' in results:
                            predictions = results.get('labels', [])
                            confidences = results.get('confidences', [])
                    
                    progress_bar.progress(100)
                    status_text.text("✅ Processing complete!")
                    time.sleep(0.5)
                    progress_bar.empty()
                    status_text.empty()
                    
                    # Display results
                    st.success(f"✅ Detection complete! Found {len(boxes)} defects")
                    
                    # Results tabs
                    tab1, tab2, tab3, tab4 = st.tabs(
                        ["📊 Results", "🔍 Detection Steps", "📦 Defect ROIs", "📈 Statistics"]
                    )
                    
                    with tab1:
                        st.subheader("Detected Defects with Bounding Boxes")
                        if boxes:
                            result_img = display_image_with_boxes(
                                test_img, boxes, predictions, confidences
                            )
                            st.image(
                                cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB),
                                caption=f"Detected {len(boxes)} defects",
                                use_container_width=True
                            )
                            
                            # Download button
                            result_rgb = cv2.cvtColor(result_img, cv2.COLOR_BGR2RGB)
                            result_pil = Image.fromarray(result_rgb)
                            
                            from io import BytesIO
                            buf = BytesIO()
                            result_pil.save(buf, format="PNG")
                            
                            st.download_button(
                                label="📥 Download Result Image",
                                data=buf.getvalue(),
                                file_name="defect_detection_result.png",
                                mime="image/png"
                            )
                        else:
                            st.info("No defects detected in the test image")
                    
                    with tab2:
                        st.subheader("Processing Pipeline Visualization")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            st.image(diff, caption="Difference Image", use_container_width=True, clamp=True)
                        
                        with col2:
                            st.image(thresh, caption="Threshold Mask", use_container_width=True, clamp=True)
                        
                        with col3:
                            st.image(clean, caption="Cleaned Mask", use_container_width=True, clamp=True)
                    
                    with tab3:
                        st.subheader("Extracted Defect Regions")
                        
                        if rois:
                            # Display ROIs in a grid
                            cols_per_row = 4
                            for i in range(0, len(rois), cols_per_row):
                                cols = st.columns(cols_per_row)
                                for j, col in enumerate(cols):
                                    idx = i + j
                                    if idx < len(rois):
                                        with col:
                                            # Validate ROI is not empty
                                            roi = rois[idx]
                                            if roi is not None and roi.size > 0 and roi.shape[0] > 0 and roi.shape[1] > 0:
                                                caption = f"ROI {idx + 1}"
                                                if predictions and idx < len(predictions):
                                                    caption += f"\n{predictions[idx]}"
                                                    if confidences and idx < len(confidences):
                                                        caption += f" ({confidences[idx]:.2f})"
                                                
                                                st.image(
                                                    roi,
                                                    caption=caption,
                                                    use_container_width=True,
                                                    clamp=True
                                                )
                                            else:
                                                st.warning(f"ROI {idx + 1}: Invalid/empty region")
                        else:
                            st.info("No defect regions extracted")
                    
                    with tab4:
                        st.subheader("Detection Statistics")
                        
                        # Metrics
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Defects", len(boxes))
                        
                        with col2:
                            avg_area = np.mean([w * h for _, _, w, h in boxes]) if boxes else 0
                            st.metric("Avg Defect Size", f"{int(avg_area)} px²")
                        
                        with col3:
                            total_area = sum([w * h for _, _, w, h in boxes]) if boxes else 0
                            st.metric("Total Defect Area", f"{int(total_area)} px²")
                        
                        with col4:
                            img_area = test_img.shape[0] * test_img.shape[1]
                            coverage = (total_area / img_area * 100) if img_area > 0 else 0
                            st.metric("Defect Coverage", f"{coverage:.2f}%")
                        
                        # Defect class distribution
                        if predictions:
                            st.subheader("Defect Classification Distribution")
                            
                            from collections import Counter
                            class_counts = Counter(predictions)
                            
                            for defect_class, count in class_counts.most_common():
                                percentage = (count / len(predictions)) * 100
                                st.markdown(f"**{defect_class}:** {count} ({percentage:.1f}%)")
                        
                        # Defect sizes
                        if boxes:
                            st.subheader("Defect Size Distribution")
                            
                            sizes = [w * h for _, _, w, h in boxes]
                            
                            col1, col2 = st.columns(2)
                            with col1:
                                st.write("**Size Statistics:**")
                                st.write(f"- Min: {min(sizes)} px²")
                                st.write(f"- Max: {max(sizes)} px²")
                                st.write(f"- Median: {int(np.median(sizes))} px²")
                            
                            with col2:
                                st.write("**Defect Locations:**")
                                for idx, (x, y, w, h) in enumerate(boxes[:5]):
                                    st.write(f"- Defect {idx + 1}: ({x}, {y})")
                                if len(boxes) > 5:
                                    st.write(f"... and {len(boxes) - 5} more")
                    
                    # Cleanup temp files
                    try:
                        os.unlink(template_path)
                        os.unlink(test_path)
                    except:
                        pass
                        
                except Exception as e:
                    st.error(f"❌ Error during processing: {str(e)}")
                    st.exception(e)
        
        else:
            st.warning("⚠️ Please upload both template and test images")
    
    # Footer
    st.divider()
    st.markdown("""
        <div style='text-align: center; color: #666; padding: 1rem;'>
            <p><strong>PCB Defect Detection System - Milestone 3</strong></p>
            <p>Frontend and Backend Integration | Real-time Inference Pipeline</p>
        </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
