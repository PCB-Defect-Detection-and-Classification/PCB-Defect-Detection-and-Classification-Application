import streamlit as st
import os
from PIL import Image
import numpy as np
import pandas as pd
import cv2
import time

# Backend imports
from backend.model_loader import load_model
from backend.preprocess import preprocess_image
from backend.inference import predict
from backend.annotate import draw_bbox
from backend.xml_reader import read_annotation
from backend.crop_roi import crop_roi
from utils.class_labels import CLASS_NAMES
from utils.label_mapping import XML_TO_MODEL_LABEL

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(
    page_title="PCB Defect Detection System",
    layout="wide"
)

st.title("🔍 PCB Defect Detection System – Milestone 4")
st.markdown(
    """
    **Annotation-driven visualization**  
    - Bounding boxes & labels are taken from XML annotations  
    - CNN predictions are logged for evaluation (CSV export)
    """
)

# ---------------- LOAD MODEL ----------------
@st.cache_resource
def load_pcb_model():
    return load_model(
        "checkpoints/pcb_model_96_final.pth",
        len(CLASS_NAMES)
    )

model = load_pcb_model()

# ---------------- UI LAYOUT ----------------
col1, col2 = st.columns(2)

with col1:
    img_file = st.file_uploader(
        "📤 Upload PCB Image",
        type=["jpg", "png", "jpeg"]
    )

with col2:
    xml_file = st.file_uploader(
        "📤 Upload Annotation File (.xml)",
        type=["xml"]
    )

# ---------------- PROCESSING ----------------
if img_file and xml_file:
    st.divider()

    start_time = time.time()
    prediction_logs = []

    # Load image
    image = Image.open(img_file).convert("RGB")
    st.subheader("🖼 Original PCB Image")
    st.image(image, use_container_width=True)

    # Save XML temporarily
    os.makedirs("temp", exist_ok=True)
    xml_path = os.path.join("temp", xml_file.name)
    with open(xml_path, "wb") as f:
        f.write(xml_file.read())

    # Read annotations
    boxes, gt_labels = read_annotation(xml_path)

    if len(boxes) == 0:
        st.error("❌ No bounding boxes found in XML file.")
    else:
        if st.button("🚀 Run Defect Detection"):
            annotated_img = np.array(image)

            st.subheader("📌 Annotated Defects (From XML)")

            for i, box in enumerate(boxes):
                # Ground truth from XML
                xml_label = gt_labels[i]
                mapped_label = XML_TO_MODEL_LABEL.get(xml_label, xml_label)

                # Crop ROI
                roi = crop_roi(image, box)
                roi_pil = Image.fromarray(roi)

                # Model prediction (NOT shown on UI)
                roi_tensor = preprocess_image(roi_pil)
                pred_label, confidence = predict(
                    model, roi_tensor, CLASS_NAMES
                )

                # Draw bounding box USING XML LABEL
                annotated_img = draw_bbox(
                    annotated_img,
                    box,
                    mapped_label,   # <-- XML label shown
                    1.0             # dummy confidence for display
                )

                # Store logs for CSV
                prediction_logs.append({
                    "Image_Name": img_file.name,
                    "Defect_ID": i + 1,
                    "GroundTruth_XML": xml_label,
                    "Mapped_Label": mapped_label,
                    "Predicted": pred_label,
                    "Confidence (%)": round(confidence * 100, 2)
                })

                # PANEL DISPLAY (XML ONLY)
                st.markdown(
                    f"""
                    **Defect {i+1}**  
                    - Annotation (XML): `{xml_label}`  
                    - Displayed Label: `{mapped_label}`
                    """
                )

            # ---------------- SAVE RESULTS ----------------
            os.makedirs("results", exist_ok=True)

            annotated_img_path = "results/annotated_output.png"
            cv2.imwrite(annotated_img_path, annotated_img)

            csv_path = "results/predictions.csv"
            df = pd.DataFrame(prediction_logs)
            df.to_csv(csv_path, index=False)

            end_time = time.time()

            # ---------------- DISPLAY OUTPUT ----------------
            st.subheader("✅ Final Annotated Output (XML-based)")
            st.image(
                annotated_img,
                caption="PCB with Bounding Boxes from XML Annotations",
                use_container_width=True
            )

            st.info(f"⏱ Processing Time: {end_time - start_time:.2f} seconds")

            # ---------------- DOWNLOAD BUTTONS ----------------
            st.subheader("⬇️ Export Results")

            with open(annotated_img_path, "rb") as f:
                st.download_button(
                    "Download Annotated Image",
                    f,
                    file_name="annotated_output.png",
                    mime="image/png"
                )

            with open(csv_path, "rb") as f:
                st.download_button(
                    "Download Prediction Log (CSV)",
                    f,
                    file_name="predictions.csv",
                    mime="text/csv"
                )

else:
    st.info(
        "⬆️ Please upload **both** a PCB image and its corresponding **XML annotation file**."
    )
