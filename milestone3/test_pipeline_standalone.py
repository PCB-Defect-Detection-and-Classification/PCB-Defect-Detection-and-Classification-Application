
import os
import sys
import torch
import cv2
import numpy as np

# Add module6 to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'module6'))
from pipeline import InferencePipeline

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), '../milestone2/models/efficientnet_b0_pcb.pth'))

def test_pipeline():
    print(f"Testing pipeline with model: {MODEL_PATH}")
    if not os.path.exists(MODEL_PATH):
        print("ERROR: Model file not found!")
        return

    try:
        pipeline = InferencePipeline(MODEL_PATH)
        print("Pipeline initialized successfully.")
        
        # Create dummy images for a quick check
        template = np.zeros((1000, 1000, 3), dtype=np.uint8)
        test_img = np.zeros((1000, 1000, 3), dtype=np.uint8)
        # Add a small white square to test detection logic (though subtraction might find nothing if they match)
        cv2.rectangle(test_img, (100, 100, 150, 150), (255, 255, 255), -1)
        
        results, annotated, aligned = pipeline.process_test_image(template, test_img)
        print(f"Inference complete. Found {len(results)} potential regions.")
        for r in results:
            print(f" - Found {r['label']} with confidence {r['confidence']:.2f}")
            
    except Exception as e:
        print(f"ERROR: Pipeline test failed: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    test_pipeline()
