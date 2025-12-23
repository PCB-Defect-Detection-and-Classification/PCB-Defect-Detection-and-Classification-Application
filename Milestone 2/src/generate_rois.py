import os
import cv2
import xml.etree.ElementTree as ET
import numpy as np

IMG_DIR = "dataset/images"
ANN_DIR = "dataset/annotations"
OUT_DIR = "roi_dataset"

ROI_SIZE = 128
PADDING_RATIO = 0.25  # 25% padding

os.makedirs(OUT_DIR, exist_ok=True)

def parse_xml(xml_path):
    tree = ET.parse(xml_path)
    root = tree.getroot()

    objects = []
    for obj in root.findall("object"):
        label = obj.find("name").text
        bnd = obj.find("bndbox")
        xmin = int(bnd.find("xmin").text)
        ymin = int(bnd.find("ymin").text)
        xmax = int(bnd.find("xmax").text)
        ymax = int(bnd.find("ymax").text)
        objects.append((label, xmin, ymin, xmax, ymax))
    return objects


def extract_rois():
    for cls in os.listdir(ANN_DIR):
        ann_cls = os.path.join(ANN_DIR, cls)
        img_cls = os.path.join(IMG_DIR, cls)

        out_cls = os.path.join(OUT_DIR, cls)
        os.makedirs(out_cls, exist_ok=True)

        roi_count = 0

        for xml_file in os.listdir(ann_cls):
            if not xml_file.endswith(".xml"):
                continue

            img_name = xml_file.replace(".xml", ".jpg")
            img_path = os.path.join(img_cls, img_name)
            xml_path = os.path.join(ann_cls, xml_file)

            if not os.path.exists(img_path):
                continue

            img = cv2.imread(img_path)
            h, w, _ = img.shape

            objects = parse_xml(xml_path)

            for i, (_, xmin, ymin, xmax, ymax) in enumerate(objects):
                bw = xmax - xmin
                bh = ymax - ymin

                pad_x = int(bw * PADDING_RATIO)
                pad_y = int(bh * PADDING_RATIO)

                x1 = max(0, xmin - pad_x)
                y1 = max(0, ymin - pad_y)
                x2 = min(w, xmax + pad_x)
                y2 = min(h, ymax + pad_y)

                roi = img[y1:y2, x1:x2]

                # CLAHE for contrast enhancement
                lab = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)
                l, a, b = cv2.split(lab)
                clahe = cv2.createCLAHE(2.0, (8, 8))
                l = clahe.apply(l)
                roi = cv2.merge((l, a, b))
                roi = cv2.cvtColor(roi, cv2.COLOR_LAB2BGR)

                roi = cv2.resize(roi, (ROI_SIZE, ROI_SIZE),
                                 interpolation=cv2.INTER_CUBIC)

                name = f"{os.path.splitext(img_name)[0]}_{roi_count}.png"
                cv2.imwrite(os.path.join(out_cls, name), roi)
                roi_count += 1

        print(f"{cls}: {roi_count} ROIs generated")

if __name__ == "__main__":
    extract_rois()
