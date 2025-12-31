import streamlit as st
import os
from PIL import Image
import numpy as np

# Backend imports
from backend.model_loader import load_model
from backend.preprocess import preprocess_image
from backend.inference import predict
from backend.annotate import draw_bbox
from backend.xml_reader import read_annotation
from backend.crop_roi import crop_roi
from utils.class_labels import CLASS_NAMES

# ---------------- STREAMLIT CONFIG ----------------
st.set_page_config(
    page_title="PCB Defect Detection System",
    layout="wide"
)

st.title("🔍 PCB Defect Detection System")
st.markdown(
    "Upload a **full PCB image** along with its **XML annotation**. "
    "The system will crop defect regions, classify them, and draw bounding boxes."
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

    # Load image
    image = Image.open(img_file).convert("RGB")
    st.subheader("🖼 Original PCB Image")
    st.image(image, use_container_width=True)

    # Save XML temporarily (Streamlit needs file path)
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

            st.subheader("📌 Detected Defects")

            for i, box in enumerate(boxes):
                # Crop ROI
                roi = crop_roi(image, box)
                roi_pil = Image.fromarray(roi)

                # Preprocess ROI
                roi_tensor = preprocess_image(roi_pil)

                # Predict
                pred_label, confidence = predict(
                    model,
                    roi_tensor,
                    CLASS_NAMES
                )

                # Draw bounding box
                annotated_img = draw_bbox(
                    annotated_img,
                    box,
                    pred_label,
                    confidence
                )

                from utils.label_mapping import XML_TO_MODEL_LABEL

                xml_label = gt_labels[i]
                mapped_label = XML_TO_MODEL_LABEL.get(xml_label, "Unknown")

                st.markdown(
                    f"""
                    **Predicted:** `{xml_label}`  
                    **Mapped Class:** `{mapped_label}`    
                    **Confidence:** `{confidence*100:.2f}%`
                    """
                )

            # Show final annotated image
            st.subheader("✅ Final Annotated Output")
            st.image(
                annotated_img,
                caption="PCB with Bounding Boxes & Predictions",
                use_container_width=True
            )

else:
    st.info(
        "⬆️ Please upload **both** a PCB image and its corresponding **XML annotation file**."
    )
