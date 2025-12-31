import os
import cv2
import xml.etree.ElementTree as ET

# --- Configuration ---
# --- Updated Configuration with Full Paths ---
# Use 'r' before the string to handle Windows backslashes correctly
IMAGE_DIR = r"C:\Users\shlok\Desktop\PCB_Github\Shlok_Biyani\Milestone 2\dataset\images\Missing_hole"
XML_DIR = r"C:\Users\shlok\Desktop\PCB_Github\Shlok_Biyani\Milestone 2\dataset\annotations\Missing_hole"
OUTPUT_DIR = "annotated_outputs"
CROP_DIR = "defect_crops"

# Create output directories
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(CROP_DIR, exist_ok=True)

def process_image_and_xml(image_path, xml_path):
    # Load the image
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Failed to load image: {image_path}")
        return

    # Parse XML
    tree = ET.parse(xml_path)
    root = tree.getroot()
    base_filename = os.path.splitext(os.path.basename(image_path))[0]

    # Process each defect (object) found in XML
    for i, obj in enumerate(root.findall("object")):
        label = obj.find("name").text
        bnd = obj.find("bndbox")

        # Extract coordinates
        xmin = int(float(bnd.find("xmin").text))
        ymin = int(float(bnd.find("ymin").text))
        xmax = int(float(bnd.find("xmax").text))
        ymax = int(float(bnd.find("ymax").text))

        # --- 1. CROP THE DEFECT ---
        # Clipping coordinates to ensure they stay within image boundaries
        h, w, _ = img.shape
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(w, xmax), min(h, ymax)

        crop = img[ymin:ymax, xmin:xmax]
        
        if crop.size > 0:
            crop_name = f"{base_filename}_crop_{i}_{label}.jpg"
            cv2.imwrite(os.path.join(CROP_DIR, crop_name), crop)

        # --- 2. DRAW BOX ON FULL IMAGE ---
        # Draw red box (0, 0, 255) and label
        cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0, 0, 255), 2)
        cv2.putText(
            img, label, (xmin, ymin - 10), 
            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
        )

    # Save the full image with all boxes
    out_path = os.path.join(OUTPUT_DIR, os.path.basename(image_path))
    cv2.imwrite(out_path, img)
    print(f"✅ Processed: {base_filename} (Found {i+1} objects)")

    print(f"Checking for XMLs in: {os.path.abspath(XML_DIR)}")

# ---------------- MAIN EXECUTION ----------------
def main():
    if not os.path.exists(XML_DIR):
        print(f"❌ Error: XML directory '{XML_DIR}' not found.")
        return

    xml_files = [f for f in os.listdir(XML_DIR) if f.endswith(".xml")]
    print(f"🔍 Found {len(xml_files)} XML files. Starting process...")

    for xml_file in xml_files:
        xml_path = os.path.join(XML_DIR, xml_file)
        base_name = os.path.splitext(xml_file)[0]
        
        # Check for multiple possible image extensions
        img_path = None
        for ext in [".JPG", ".jpg", ".png", ".jpeg", ".PNG"]:
            temp_path = os.path.join(IMAGE_DIR, base_name + ext)
            if os.path.exists(temp_path):
                img_path = temp_path
                break
        
        if img_path:
            process_image_and_xml(img_path, xml_path)
        else:
            print(f"⚠ Missing image for: {xml_file}")

    print(f"\n🎉 Done! Full images in '{OUTPUT_DIR}', individual crops in '{CROP_DIR}'.")

if __name__ == "__main__":
    main()