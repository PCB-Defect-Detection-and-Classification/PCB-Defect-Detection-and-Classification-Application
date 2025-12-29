import os
import sys
import io
import base64
import cv2
import numpy as np

# Add current directory to path so we can import app
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app import app

def run_simulation():
    print("Starting simulation...")
    
    # paths to images
    base_path = os.path.dirname(os.path.abspath(__file__))
    root_path = os.path.abspath(os.path.join(base_path, '../../'))
    
    template_path = os.path.join(root_path, 'PCB-master/PCB_DATASET/PCB_USED/01.JPG')
    test_path = os.path.join(root_path, 'PCB-master/PCB_DATASET/images/Missing_hole/01_missing_hole_01.jpg')
    
    print(f"Template: {template_path}")
    print(f"Test: {test_path}") 
    
    if not os.path.exists(template_path):
        print("Error: Template not found")
        return
    if not os.path.exists(test_path):
        print("Error: Test not found")
        return
        
    # Create output dir
    output_dir = os.path.join(base_path, 'simulation_output')
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    client = app.test_client()
    
    # 1. Test Prediction
    print("\n1. Testing Prediction Endpoint...")
    with open(template_path, 'rb') as t, open(test_path, 'rb') as f:
        data = {
            'template': (t, '01.JPG'),
            'test': (f, 'test.jpg')
        }
        response = client.post('/predict', data=data, content_type='multipart/form-data')
        
    if response.status_code != 200:
        print(f"Error: Prediction failed with {response.status_code}")
        print(response.get_json())
        return
        
    result = response.get_json()
    session_id = result.get('session_id')
    print(f"Success! Session ID: {session_id}")
    print(f"Defects Found: {len(result['results'])}")
    
    # Save annotated image
    img_data = base64.b64decode(result['annotated_image'])
    annotated_path = os.path.join(output_dir, 'result_annotated.jpg')
    with open(annotated_path, 'wb') as f:
        f.write(img_data)
    print(f"Saved annotated image to {annotated_path}")
    
    # 2. Test Export
    print("\n2. Testing Export Endpoint...")
    if not session_id:
        print("Error: No session ID returned")
        return
        
    download_response = client.get(f'/download/{session_id}')
    
    if download_response.status_code == 200:
        zip_path = os.path.join(output_dir, 'export.zip')
        with open(zip_path, 'wb') as f:
            f.write(download_response.data)
        print(f"Success! Saved export ZIP to {zip_path}")
    else:
        print(f"Error: Download failed with {download_response.status_code}")

if __name__ == "__main__":
    run_simulation()
