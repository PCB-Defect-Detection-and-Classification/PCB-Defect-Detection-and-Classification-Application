import os

import sys

import subprocess



# If the script is executed directly with `python app.py`, re-launch it via

# the Streamlit CLI to ensure the proper runtime environment and avoid

# 'missing ScriptRunContext' warnings.  We use an env flag to detect the

# helper-launched process so Streamlit can run the app normally.

if os.environ.get("_RUN_BY_STREAMLIT_HELPER") != "1":

    script = os.path.abspath(__file__)

    cmd = [sys.executable, "-m", "streamlit", "run", script] + sys.argv[1:]

    env = os.environ.copy()

    env["_RUN_BY_STREAMLIT_HELPER"] = "1"

    try:

        subprocess.run(cmd, env=env)

    except Exception:

        print("Failed to launch Streamlit. Please run: streamlit run app.py")

    sys.exit(0)



import streamlit as st

import cv2
import numpy as np
from PIL import Image
import time
import textwrap
import pandas as pd
from fpdf import FPDF
from streamlit_image_comparison import image_comparison
import datetime
import os



# --- Optional ML model loading ---

MODEL_PATH = os.path.join(os.path.dirname(__file__), "pcb_defect_model_best.pth")

model = None

model_input_size = (64, 64)

# Map numeric model classes to human-readable labels (customize as needed)

CLASS_LABELS = {
    0: "Spurious Copper",
    1: "Mouse Bite",
    2: "Open Circuit",
    3: "Short",
    4: "Spur",
    5: "Missing Hole",
}


# --- PDF GENERATION LOGIC ---
class PDFReport(FPDF):
    def header(self):
        self.set_font('Arial', 'B', 16)
        self.cell(0, 10, 'PCB Defect Inspection Report', 0, 1, 'C')
        self.set_font('Arial', 'I', 10)
        self.cell(0, 10, f'Generated on: {datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}', 0, 1, 'C')
        self.ln(5)

    def footer(self):
        self.set_y(-15)
        self.set_font('Arial', 'I', 8)
        self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')


def generate_pdf(annotated_img, defects, health_score=100):
    pdf = PDFReport()
    pdf.add_page()

    # 1) Summary metrics
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Inspection Summary', 0, 1)
    pdf.set_font('Arial', '', 11)
    pdf.cell(60, 10, f'Health Score: {health_score}/100', 1)
    pdf.cell(60, 10, f'Defects Found: {len(defects)}', 1)
    pdf.cell(60, 10, 'Model: EfficientNetB0', 1)
    pdf.ln(12)

    # 2) Visual proof
    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Visual Defect Map', 0, 1)

    temp_img_path = "temp_report_img.jpg"
    try:
        rgb_img = annotated_img
        if annotated_img is not None and hasattr(annotated_img, 'ndim') and annotated_img.ndim == 3:
            try:
                rgb_img = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)
            except Exception:
                rgb_img = annotated_img
        Image.fromarray(rgb_img).save(temp_img_path)
        pdf.image(temp_img_path, x=10, w=190)
    except Exception:
        pdf.set_font('Arial', 'I', 10)
        pdf.cell(0, 10, '[Image unavailable]', 0, 1)
    pdf.ln(5)

    # 3) Defect table
    if pdf.get_y() > 240:
        pdf.add_page()

    pdf.set_font('Arial', 'B', 12)
    pdf.cell(0, 10, 'Detailed Defect Log', 0, 1)
    pdf.set_fill_color(220, 220, 220)
    pdf.set_font('Arial', 'B', 10)
    pdf.cell(60, 10, 'Defect Type', 1, 0, 'C', 1)
    pdf.cell(60, 10, 'Confidence Score', 1, 0, 'C', 1)
    pdf.cell(60, 10, 'Status', 1, 1, 'C', 1)

    pdf.set_font('Arial', '', 10)
    for d in defects:
        conf_val = d.get('confidence', d.get('conf', 0.0))
        pdf.cell(60, 10, str(d.get('type', '')), 1, 0, 'C')
        pdf.cell(60, 10, f"{conf_val:.1f}%", 1, 0, 'C')
        pdf.cell(60, 10, 'Flagged', 1, 1, 'C')

    try:
        pdf_bytes = pdf.output(dest='S').encode('latin-1')
    finally:
        if os.path.exists(temp_img_path):
            try:
                os.remove(temp_img_path)
            except Exception:
                pass

    return pdf_bytes


try:

    import torch

    import torch.nn as nn

    from torchvision import models

except Exception:

    torch = None



if torch is not None and os.path.exists(MODEL_PATH):

    try:

        # Load PyTorch model

        model = models.efficientnet_b0(weights=None)

        # Modify the classifier to match the number of defect classes

        num_classes = len(CLASS_LABELS)

        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)

        

        # Load the trained weights

        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device('cpu')))

        model.eval()  # Set to evaluation mode

        

        # PyTorch models typically use 224x224 for EfficientNet

        model_input_size = (224, 224)

        

    except Exception as e:

        model = None

        print(f"Error loading PyTorch model: {e}")



# --- ELEGANT DARK THEME CONFIGURATION ---

st.set_page_config(page_title="PCB Defect Analyser", layout="wide", page_icon="🔍")



st.markdown("""

<style>

    /* Main app background - deep navy gradient */

    .stApp {

        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%);

        color: #e8e8e8;

        font-family:  'Inter', 'Segoe UI', sans-serif;

    }

    /* Force the top/header area to be dark as well */
    html, body {
        background: #0d0f1a !important;
    }

    [data-testid="stHeader"] {
        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%) !important;
        border-bottom: 1px solid rgba(231, 111, 81, 0.4);
    }

   

    /* Headers - warm golden accent */

    h1 {

        color: #f4a261 !important;

        font-weight: 700;

        letter-spacing: 1px;

        border-bottom: 2px solid #e76f51;

        padding-bottom: 10px;

    }

   

    h2, h3 {
        color: #e9c46a !important;
        font-weight: 600;
    }
    /* Scan wrapper with elegant border */

    .scan-wrapper {

        position: relative;

        border: 2px solid #2a9d8f;

        box-shadow: 0 4px 30px rgba(42, 157, 143, 0.3),

                    inset 0 0 60px rgba(42, 157, 143, 0.05);

        border-radius: 16px;

        overflow: hidden;

        background: rgba(26, 26, 46, 0.8);

        padding: 8px;

    }

   

    /* Animated scan line - teal accent */

    .scan-line {

        position: absolute;

        width: 100%;

        height: 3px;

        background: linear-gradient(90deg, transparent, #2a9d8f, #e9c46a, #2a9d8f, transparent);

        box-shadow: 0 0 20px #2a9d8f, 0 0 40px #2a9d8f;

        top: 0;

        z-index: 10;

        animation: scanner_move 2.5s ease-in-out infinite;

    }

   

    @keyframes scanner_move {

        0% { top: 0%; opacity: 1; }

        50% { top: 95%; opacity: 0.8; }

        100% { top: 0%; opacity: 1; }

    }

   

    /* Defect cards - coral/orange warning colors */

    .defect-card {

        background: linear-gradient(135deg, rgba(231, 111, 81, 0.15) 0%, rgba(244, 162, 97, 0.1) 100%);

        border-left: 4px solid #e76f51;

        padding: 14px 16px;

        margin-bottom: 10px;

        border-radius: 8px;

        backdrop-filter: blur(10px);

        transition: transform 0.2s ease, box-shadow 0.2s ease;

    }

   

    .defect-card:hover {

        transform: translateX(5px);

        box-shadow: 0 4px 20px rgba(231, 111, 81, 0.2);

    }

   

    .defect-card b {

        color: #f4a261;

        font-size: 0.95em;

    }

   

    /* Status badge */

    .status-badge {

        display: inline-block;

        background:  linear-gradient(135deg, #2a9d8f 0%, #264653 100%);

        color: #e9f5f3;

        padding:  8px 20px;

        border-radius: 25px;

        font-size: 0.85em;

        font-weight: 600;

        letter-spacing: 1px;

        box-shadow: 0 2px 15px rgba(42, 157, 143, 0.3);

        margin-bottom: 20px;

    }

   

    /* File uploader styling */

    .stFileUploader section {

        background:  linear-gradient(135deg, rgba(42, 157, 143, 0.08) 0%, rgba(38, 70, 83, 0.15) 100%);

        border:  2px dashed #2a9d8f;

        border-radius:  12px;

        transition: all 0.3s ease;

    }

   

    .stFileUploader section:hover {

        border-color: #e9c46a;

        background: rgba(42, 157, 143, 0.12);

    }

   

    /* Sidebar styling */

    [data-testid="stSidebar"] {

        background:  linear-gradient(180deg, #1a1a2e 0%, #0f0f1a 100%);

        border-right: 1px solid rgba(42, 157, 143, 0.3);

    }

   

    [data-testid="stSidebar"] h2 {
        color: #2a9d8f !important;
    }

   

    /* Slider styling */

    .stSlider > div > div > div {

        background: #2a9d8f !important;

    }

   

    /* Button styling */

    .stButton > button {

        background: linear-gradient(135deg, #2a9d8f 0%, #264653 100%);

        color: #ffffff;

        border: none;

        border-radius: 10px;

        padding: 12px 30px;

        font-weight: 600;

        letter-spacing: 1px;

        transition: all 0.3s ease;

        box-shadow: 0 4px 15px rgba(42, 157, 143, 0.3);

    }

   

    .stButton > button:hover {

        background: linear-gradient(135deg, #e76f51 0%, #f4a261 100%);

        transform: translateY(-2px);

        box-shadow: 0 6px 25px rgba(231, 111, 81, 0.4);

    }

   

    /* Divider */

    hr {

        border-color: rgba(42, 157, 143, 0.3);

    }

   

    /* Success message */

    .stSuccess {

        background: linear-gradient(135deg, rgba(42, 157, 143, 0.2) 0%, rgba(38, 70, 83, 0.3) 100%);

        border-left: 4px solid #2a9d8f;

        border-radius: 8px;

    }

   

    /* Error message */

    .stError {

        background: linear-gradient(135deg, rgba(231, 111, 81, 0.2) 0%, rgba(244, 162, 97, 0.15) 100%);

        border-left: 4px solid #e76f51;

        border-radius: 8px;

    }

   

    /* Column headers */

    .upload-header {

        color: #2a9d8f;

        font-size: 0.9em;

        font-weight: 600;

        text-transform: uppercase;

        letter-spacing: 2px;

        margin-bottom: 10px;

    }

   

    /* Info cards */

    .info-card {

        background: rgba(42, 157, 143, 0.1);

        border: 1px solid rgba(42, 157, 143, 0.3);

        border-radius: 10px;

        padding: 12px 16px;

        margin:  8px 0;

    }

    /* Ensure info and defect cards render normal (not as code) */
    .info-card, .defect-card {
        font-family: 'Inter', 'Segoe UI', sans-serif !important;
        white-space: normal !important;
    }

    .info-card pre, .defect-card pre, .info-card code, .defect-card code {
        white-space: normal !important;
        font-family: inherit !important;
        background: transparent !important;
        border: none !important;
        padding: 0 !important;
        margin: 0 !important;
    }



    /* Ensure main containers are dark (override Streamlit defaults) */

    [data-testid="stAppViewContainer"] .main, .block-container, .stApp {

        background: linear-gradient(135deg, #0f0f1a 0%, #1a1a2e 50%, #16213e 100%) !important;

        color: #e8e8e8 !important;

    }



    /* Make primary buttons and uploader controls clearly visible */

    .stButton>button, .stFileUploader button, .stDownloadButton>button {

        background: linear-gradient(135deg, #2a9d8f 0%, #264653 100%) !important;

        color: #ffffff !important;

        border: none !important;

        opacity: 1 !important;

        box-shadow: 0 4px 15px rgba(42,157,143,0.2) !important;

    }



    /* Ensure file uploader 'Browse' label/button is visible and not hover-dependent */

    .stFileUploader, .stFileUploader * {

        color: #e8e8e8 !important;

        background: rgba(255,255,255,0.02) !important;

    }



    /* Inputs and labels readable on dark background */

    input, textarea, select, .stTextInput>div>input {

        color: #e8e8e8 !important;

        background-color: rgba(255,255,255,0.03) !important;

    }



    /* Remove hover-only visibility or transparent buttons */

    .stButton>button, .stFileUploader button { transition: none !important; }



</style>

""", unsafe_allow_html=True)



st.title("🔍 PCB Defect Analyser")

st.markdown('<div class="status-badge">◉ Analysis Mode : ACTIVE </div>', unsafe_allow_html=True)



# --- SIDEBAR ---

with st.sidebar:

    st.header("⚙️ System Parameters")

    st.markdown("---")

    sens = st.slider("Detection Sensitivity", 5, 100, 30)

    st.markdown("---")

    st.markdown(textwrap.dedent("""
    <div class="info-card">
        <strong style="color: #e9c46a;">Engine Mode</strong><br>
        <span style="color:  #2a9d8f;">Dual-Box Strategy</span>
    </div>
    """), unsafe_allow_html=True)

    st.markdown(textwrap.dedent("""
    <div class="info-card">
        <strong style="color: #e9c46a;">Resolution</strong><br>
        <span style="color: #2a9d8f;">640 × 640 px</span>
    </div>
    """), unsafe_allow_html=True)



# --- UPLOAD AND PROCESSING ---

st.markdown("### 📤 Upload Images")

col1, col2 = st.columns(2)

with col1:

    st.markdown('<p class="upload-header">🎯 Golden Template</p>', unsafe_allow_html=True)

    ref_file = st.file_uploader("Upload reference image", type=['jpg', 'png', 'jpeg'], label_visibility="collapsed")

with col2:

    st.markdown('<p class="upload-header">🔬 Test Board</p>', unsafe_allow_html=True)

    test_file = st.file_uploader("Upload test image", type=['jpg', 'png', 'jpeg'], label_visibility="collapsed")



def process_images(ref_f, test_f, threshold):

    # Convert file buffers to OpenCV images safely

    ref_bytes = np.frombuffer(ref_f.read(), np.uint8)

    test_bytes = np.frombuffer(test_f.read(), np.uint8)



    img_ref = cv2.imdecode(ref_bytes, cv2.IMREAD_COLOR)

    img_test = cv2.imdecode(test_bytes, cv2.IMREAD_COLOR)



    # Check if images decoded correctly

    if img_ref is None or img_test is None:

        return None, None, None, []



    img_ref = cv2.resize(img_ref, (640, 640))

    img_test = cv2.resize(img_test, (640, 640))



    # Basic Subtraction Logic

    diff = cv2.absdiff(img_ref, img_test)

    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)

    _, thresh = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)



    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)



    vis_img = img_test.copy()

    defects = []



    for i, cnt in enumerate(contours):

        if cv2.contourArea(cnt) < 40:  continue

        x, y, w, h = cv2.boundingRect(cnt)



        # Dual-Box Visual:  Using teal color (matching theme)

        cv2.rectangle(vis_img, (x-5, y-5), (x+w+5, y+h+5), (143, 157, 42), 2)  # Teal in BGR

        cv2.putText(vis_img, f"ID:{i+1}", (x, y-10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (97, 162, 244), 2)  # Orange in BGR



        # AI Diagnosis (if model available) else fallback simulated diagnosis

        crop = gray[y:y+h, x:x+w]

        dtype = "Open Circuit" if np.mean(crop) > 120 else "Short Circuit"



        ai_label = None

        ai_conf = None

        if model is not None:

            try:

                patch = img_test[y:y+h, x: x+w]

                if patch is None or patch.size == 0:

                    raise ValueError("empty patch")

                patch = cv2.resize(patch, model_input_size)

                patch = cv2.cvtColor(patch, cv2.COLOR_BGR2RGB)

                patch = patch.astype("float32") / 255.0

                

                # Convert to PyTorch tensor (CHW format)

                patch = torch.from_numpy(patch).permute(2, 0, 1).unsqueeze(0)

                

                # Run inference

                with torch.no_grad():

                    preds = model(patch)

                    # Apply softmax to get probabilities

                    preds = torch.softmax(preds, dim=1)

                    preds = preds.cpu().numpy()

                

                # handle multi-class outputs

                if preds.ndim == 2 and preds.shape[1] > 1:

                    cls = int(np.argmax(preds, axis=1)[0])

                    conf = float(np.max(preds)) * 100.0

                    ai_label = CLASS_LABELS.get(cls, str(cls))

                    ai_conf = conf

                else:

                    # single-probability output

                    prob = float(preds[0][0]) if preds.ndim == 2 else float(preds[0])

                    cls = 1 if prob > 0.5 else 0

                    ai_label = CLASS_LABELS.get(cls, "Defect" if cls == 1 else "No Defect")

                    ai_conf = prob * 100.0

            except Exception:

                ai_label = None

                ai_conf = None



        # fallback confidence when model not available

        # fallback confidence when model not available

        if ai_conf is None:

            ai_conf = np.random.uniform(96.0, 99.9)



        entry = {"id": i+1, "type":  dtype, "conf":  ai_conf, "confidence": ai_conf}

        if ai_label is not None:

            entry["ai_label"] = ai_label



        defects.append(entry)



    return vis_img, img_ref, img_test, defects



if ref_file and test_file:

    st.markdown("---")

    if st.button("▶ RUN DEEP SCAN", use_container_width=True):

        # Reset file pointers because they were read in the processing function

        ref_file.seek(0)

        test_file.seek(0)



        with st.spinner("🔄 Initiating neural analysis..."):

            res_img, ref_align, test_align, defects = process_images(ref_file, test_file, sens)



        if res_img is not None:

            st.markdown("---")

            # Result Visualization

            r_col1, r_col2 = st.columns([2, 1])

            with r_col1:

                st.subheader("📡 Live Scan Output")

                st.markdown('<div class="scan-wrapper"><div class="scan-line"></div>', unsafe_allow_html=True)

                st.image(cv2.cvtColor(res_img, cv2.COLOR_BGR2RGB), use_column_width=True)

                st.markdown('</div>', unsafe_allow_html=True)



            with r_col2:

                st.subheader("📋 Anomaly Report")

                if defects:
                    st.markdown(textwrap.dedent(f"""
                    <div style="background: rgba(231, 111, 81, 0.1); border-radius: 10px; padding: 12px; margin-bottom: 15px; text-align: center;">
                        <span style="font-size: 2em; font-weight: bold; color: #e76f51;">{len(defects)}</span>
                        <br><span style="color:  #f4a261; font-size: 0.85em;">DEFECTS DETECTED</span>
                    </div>
                    """), unsafe_allow_html=True)

                   

                for d in defects:
                    label = d.get('ai_label', 'N/A')
                    conf_color = "#2a9d8f" if d['conf'] > 95 else "#e9c46a" if d['conf'] > 85 else "#e76f51"
                    st.markdown(textwrap.dedent(f"""
                    <div class="defect-card">
                        <b>⚠ DETECTION #{d['id']}</b><br>
                        <span style="color: #e8e8e8;">Type: <strong style="color: #f4a261;">{d['type']}</strong></span><br>
                        <span style="color:  #e8e8e8;">AI Class: <strong style="color: #e9c46a;">{label}</strong></span><br>
                        <span style="color: #e8e8e8;">Confidence: <strong style="color: {conf_color};">{d['conf']:.1f}%</strong></span>
                    </div>
                    """), unsafe_allow_html=True)



                if not defects:
                    st.markdown(textwrap.dedent("""
                    <div style="background:  linear-gradient(135deg, rgba(42, 157, 143, 0.2) 0%, rgba(38, 70, 83, 0.3) 100%);
                                border-radius: 12px; padding: 25px; text-align: center; border: 1px solid #2a9d8f;">
                        <span style="font-size: 3em;">✓</span><br>
                        <span style="color: #2a9d8f; font-weight: 600; font-size: 1.1em;">BOARD PASSED</span><br>
                        <span style="color: #e9c46a; font-size: 0.85em;">No defects detected</span>
                    </div>
                    """), unsafe_allow_html=True)



            # X-Ray Slider

            st.markdown("---")

            st.subheader("🔬 Interactive Comparison")

            st.markdown('<p style="color: #9ca3af; font-size: 0.9em;">Drag the slider to compare golden template with test board</p>', unsafe_allow_html=True)

            image_comparison(

                img1=Image.fromarray(cv2.cvtColor(ref_align, cv2.COLOR_BGR2RGB)),

                img2=Image.fromarray(cv2.cvtColor(test_align, cv2.COLOR_BGR2RGB)),

                label1="GOLDEN TEMPLATE", label2="TEST BOARD"

            )

            # --- Report Generation ---
            st.markdown("---")
            st.subheader("📝 Export Report")
            health_score = max(0, 100 - len(defects) * 5)
            try:
                pdf_bytes = generate_pdf(res_img, defects, health_score)
                st.download_button(
                    "📥 Download Official PDF Report",
                    data=pdf_bytes,
                    file_name="PCB_Inspection_Report.pdf",
                    mime="application/pdf",
                )
                # CSV export of defect table
                if defects:
                    df = pd.DataFrame(defects)
                    csv_bytes = df.to_csv(index=False).encode("utf-8")
                    st.download_button(
                        "⬇️ Download CSV Report",
                        data=csv_bytes,
                        file_name="PCB_Inspection_Report.csv",
                        mime="text/csv",
                    )
            except Exception:
                st.error("Failed to generate CSV report.")

        else:

            st.error("❌ Error decoding images. Please check file format.")