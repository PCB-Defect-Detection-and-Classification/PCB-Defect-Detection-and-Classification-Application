import streamlit as st
from PIL import Image
from backend import PCBInference

# Page Configuration
st.set_page_config(page_title="PCB Defect Detector", layout="wide")

st.title("🔍 High-Precision PCB Defect Detection")
st.markdown("---")

# Module 6: Initialize Backend
@st.cache_resource
def load_backend():
    return PCBInference("./models/efficientnet_pcb.pth")

backend = load_backend()

# Sidebar for Uploads (Module 5)
st.sidebar.header("Upload Center")
uploaded_file = st.sidebar.file_uploader("Choose a PCB image...", type=["jpg", "png", "jpeg"])

col1, col2 = st.columns(2)

if uploaded_file is not None:
    # 1. Display Original
    input_image = Image.open(uploaded_file)
    with col1:
        st.subheader("Original Image")
        st.image(input_image, use_container_width=True)

    # 2. Run Inference (Module 6 Integration)
    with st.spinner('Analyzing circuit patterns...'):
        annotated_img, result_label, confidence = backend.predict(input_image)

    # 3. Display Results (Module 5 Deliverable)
    with col2:
        st.subheader("Inspection Result")
        st.image(annotated_img, use_container_width=True)
        
        if result_label == "Defect":
            st.error(f"STATUS: {result_label} Detected")
        else:
            st.success(f"STATUS: PCB is {result_label}")
        
        st.metric("Confidence Score", f"{confidence:.2f}%")

else:
    st.info("Please upload a PCB image from the sidebar to begin inspection.")
    # Show a placeholder image for better UI feel
    st.image("https://via.placeholder.com/800x400.png?text=Awaiting+PCB+Upload", use_container_width=True)

# Footer Logs (Module 6 Deliverable)
st.markdown("---")
st.caption("Backend Status: Operational | Model: EfficientNet-B0 | Device: GPU Enabled")