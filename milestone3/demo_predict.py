
import requests
import os
import base64

def run_prediction_test():
    url = "http://127.0.0.1:5000/predict"
    template_path = r"c:\Users\dheer\Desktop\infosys\PCB-master\PCB_DATASET\PCB_USED\01.JPG"
    test_path = r"c:\Users\dheer\Desktop\infosys\PCB-master\PCB_DATASET\images\Missing_hole\01_missing_hole_01.jpg"
    
    if not os.path.exists(template_path) or not os.path.exists(test_path):
        print("Missing test images.")
        return

    files = {
        'template': open(template_path, 'rb'),
        'test': open(test_path, 'rb')
    }
    
    print("Sending request to /predict...")
    response = requests.post(url, files=files)
    
    if response.status_code == 200:
        data = response.json()
        print(f"Success! Found {len(data['results'])} defects.")
        for i, res in enumerate(data['results']):
            print(f"Defect {i+1}: {res['label']} at {res['bbox']} with confidence {res['confidence']:.2f}")
            
        # Save the annotated image to show the user
        annotated_data = base64.b64decode(data['annotated_image'])
        output_path = r"c:\Users\dheer\.gemini\antigravity\brain\ca983528-cdf3-41dc-9da6-1a79f481d8f2\demo_result.png"
        with open(output_path, "wb") as f:
            f.write(annotated_data)
        print(f"Saved annotated result to {output_path}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

if __name__ == "__main__":
    run_prediction_test()
