from src.processing import subtract_and_threshold
from src.extraction import extract_roi
import cv2, os

# Modify this path for local or colab
base_path = "YOUR LOCAL PATH HERE"

tpl_path = os.path.join(base_path, "PCB_USED/12.JPG")
test_path = os.path.join(base_path, "images/Missing_hole/12_missing_hole_08.jpg")

template = cv2.imread(tpl_path, 0)
test = cv2.imread(test_path, 0)

diff, thresh, clean = subtract_and_threshold(template, test)
output = extract_roi(clean, test, "output/cropped", "Missing_hole", "12")
