import os
import xml.etree.ElementTree as ET
from PIL import Image
import shutil
import glob

def process_spurious_copper():
    # Paths
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))
    # Assuming script is in milestone2/module3
    user_root = os.path.abspath(os.path.join(BASE_DIR, "../../")) 
    
    xml_dir = os.path.join(user_root, "PCB-master/PCB_DATASET/Annotations/Spurious_copper")
    img_dir = os.path.join(user_root, "PCB-master/PCB_DATASET/images/Spurious_copper")
    dest_dir = os.path.join(user_root, "module2_outputs/labeled_samples/spurious_copper")
    
    print(f"XML Dir: {xml_dir}")
    print(f"Img Dir: {img_dir}")
    print(f"Dest Dir: {dest_dir}")
    
    if not os.path.exists(xml_dir) or not os.path.exists(img_dir):
        print("Source directories not found!")
        return

    # Clear destination directory
    if os.path.exists(dest_dir):
        print(f"Clearing destination directory: {dest_dir}")
        shutil.rmtree(dest_dir)
    os.makedirs(dest_dir)

    xml_files = glob.glob(os.path.join(xml_dir, "*.xml"))
    print(f"Found {len(xml_files)} XML files.")

    count = 0
    for xml_file in xml_files:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        filename = root.find('filename').text
        image_path = os.path.join(img_dir, filename)
        
        if not os.path.exists(image_path):
            print(f"Image not found: {image_path}")
            continue
            
        try:
            img = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"Error opening image {image_path}: {e}")
            continue

        for i, obj in enumerate(root.findall('object')):
            name = obj.find('name').text
            if name != 'spurious_copper':
                continue
                
            bndbox = obj.find('bndbox')
            xmin = int(bndbox.find('xmin').text)
            ymin = int(bndbox.find('ymin').text)
            xmax = int(bndbox.find('xmax').text)
            ymax = int(bndbox.find('ymax').text)
            
            # Crop
            crop = img.crop((xmin, ymin, xmax, ymax))
            
            # Save
            base_name = os.path.splitext(filename)[0]
            save_name = f"{base_name}_crop_{i}.jpg"
            save_path = os.path.join(dest_dir, save_name)
            crop.save(save_path)
            count += 1
            
    print(f"Processed {len(xml_files)} files. Created {count} crops.")

if __name__ == "__main__":
    process_spurious_copper()
