from flask import Flask, render_template, request, jsonify, send_file
import os
import cv2
import numpy as np
import base64
import sys
import uuid
import csv
import zipfile
import io
import shutil

# Add module6 to path (adjusted for milestone4 structure)
sys.path.append(os.path.join(os.path.dirname(__file__), '../../milestone3/module6'))
from pipeline import InferencePipeline, image_to_base64

app = Flask(__name__)

# Initialize Pipeline
# Assuming model is in milestone2/models
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../milestone2/models/efficientnet_b0_pcb.pth'))
pipeline = InferencePipeline(MODEL_PATH)

# Ensure downloads directory exists
DOWNLOAD_FOLDER = os.path.join(os.path.dirname(__file__), 'static', 'downloads')
if not os.path.exists(DOWNLOAD_FOLDER):
    os.makedirs(DOWNLOAD_FOLDER)

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if 'template' not in request.files or 'test' not in request.files:
        return jsonify({'error': 'Missing files'}), 400
    
    template_file = request.files['template']
    test_file = request.files['test']
    
    # Read images
    template_np = np.frombuffer(template_file.read(), np.uint8)
    template_img = cv2.imdecode(template_np, cv2.IMREAD_COLOR)
    
    test_np = np.frombuffer(test_file.read(), np.uint8)
    test_img = cv2.imdecode(test_np, cv2.IMREAD_COLOR)
    
    if template_img is None or test_img is None:
        return jsonify({'error': 'Invalid image format'}), 400
        
    try:
        # Run Pipeline
        results, annotated, aligned = pipeline.process_test_image(template_img, test_img)
        
        # Save results for export
        session_id = str(uuid.uuid4())
        session_dir = os.path.join(DOWNLOAD_FOLDER, session_id)
        os.makedirs(session_dir)
        
        # Save annotated image
        cv2.imwrite(os.path.join(session_dir, 'annotated_result.jpg'), annotated)
        cv2.imwrite(os.path.join(session_dir, 'aligned_test.jpg'), aligned)
        
        # Save CSV log
        csv_path = os.path.join(session_dir, 'prediction_log.csv')
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(['Defect Class', 'Confidence', 'BBox_X', 'BBox_Y', 'BBox_W', 'BBox_H'])
            for res in results:
                x, y, w, h = res['bbox']
                writer.writerow([res['label'], f"{res['confidence']:.4f}", x, y, w, h])
        
        # Prepare response
        response = {
            'results': results,
            'annotated_image': image_to_base64(annotated),
            'aligned_image': image_to_base64(aligned),
            'template_image': image_to_base64(template_img),
            'session_id': session_id
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/download/<session_id>')
def download_results(session_id):
    try:
        session_dir = os.path.join(DOWNLOAD_FOLDER, session_id)
        if not os.path.exists(session_dir):
            return "Session expired or invalid", 404
            
        # Create ZIP in memory
        memory_file = io.BytesIO()
        with zipfile.ZipFile(memory_file, 'w', zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(session_dir):
                for file in files:
                    file_path = os.path.join(root, file)
                    zf.write(file_path, os.path.basename(file_path))
        
        memory_file.seek(0)
        
        return send_file(
            memory_file,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'pcb_defect_results_{session_id[:8]}.zip'
        )
    except Exception as e:
        return str(e), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
