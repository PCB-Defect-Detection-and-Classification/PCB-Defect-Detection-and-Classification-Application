from flask import Flask, render_template, request, jsonify
import os
import cv2
import numpy as np
import base64
import sys

# Add module6 to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'module6'))
from pipeline import InferencePipeline, image_to_base64

app = Flask(__name__)

# Initialize Pipeline
# Assuming model is in milestone2/models
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../../milestone2/models/efficientnet_b0_pcb.pth'))
pipeline = InferencePipeline(MODEL_PATH)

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
        
        # Prepare response
        response = {
            'results': results,
            'annotated_image': image_to_base64(annotated),
            'aligned_image': image_to_base64(aligned),
            'template_image': image_to_base64(template_img)
        }
        return jsonify(response)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, port=5000)
