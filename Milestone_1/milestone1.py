import cv2
import numpy as np
import os
import matplotlib.pyplot as plt

print("Running milestone1.py...")   # This will confirm the file is running

# ---------- PATHS ----------
BASE_DIR = os.path.dirname(__file__)
DATA_DIR = os.path.join(BASE_DIR, "data")

TEMPLATE_PATH = os.path.join(DATA_DIR, "template", "template_01.JPG")
TEST_PATH     = os.path.join(DATA_DIR, "test", "test_01.jpg")

MASK_DIR        = os.path.join(DATA_DIR, "masks")
MASK_CLEAN_DIR  = os.path.join(DATA_DIR, "masks_clean")
ROI_DIR         = os.path.join(DATA_DIR, "rois")

os.makedirs(MASK_DIR, exist_ok=True)
os.makedirs(MASK_CLEAN_DIR, exist_ok=True)
os.makedirs(ROI_DIR, exist_ok=True)

MIN_DEFECT_AREA = 50


def load_images():
    template = cv2.imread(TEMPLATE_PATH)
    test = cv2.imread(TEST_PATH)

    if template is None:
        raise FileNotFoundError(f"Template not found: {TEMPLATE_PATH}")
    if test is None:
        raise FileNotFoundError(f"Test image not found: {TEST_PATH}")

    if template.shape[:2] != test.shape[:2]:
        test = cv2.resize(test, (template.shape[1], template.shape[0]))

    return template, test


def subtract_and_threshold(template_bgr, test_bgr):
    template_gray = cv2.cvtColor(template_bgr, cv2.COLOR_BGR2GRAY)
    test_gray     = cv2.cvtColor(test_bgr, cv2.COLOR_BGR2GRAY)

    diff = cv2.absdiff(test_gray, template_gray)
    diff_blur = cv2.GaussianBlur(diff, (5, 5), 0)

    _, mask = cv2.threshold(diff_blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    cv2.imwrite(os.path.join(MASK_DIR, "mask_01.png"), mask)
    print("[INFO] Raw mask saved.")
    return mask


def clean_mask(mask):
    kernel = np.ones((3, 3), np.uint8)

    mask_clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    mask_clean = cv2.dilate(mask_clean, kernel, iterations=1)

    cv2.imwrite(os.path.join(MASK_CLEAN_DIR, "mask_clean_01.png"), mask_clean)
    print("[INFO] Cleaned mask saved.")
    return mask_clean


def extract_rois(mask_clean, test_bgr):
    contours, _ = cv2.findContours(mask_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    roi_count = 0
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        if w*h < MIN_DEFECT_AREA:
            continue

        roi = test_bgr[y:y+h, x:x+w]
        roi = cv2.resize(roi, (128, 128))

        cv2.imwrite(os.path.join(ROI_DIR, f"roi_{roi_count}.png"), roi)
        roi_count += 1

    print(f"[INFO] Saved {roi_count} ROI(s).")


def visualize(template_bgr, test_bgr, mask, mask_clean):
    plt.figure(figsize=(10, 6))

    plt.subplot(2, 2, 1)
    plt.title("Template")
    plt.imshow(cv2.cvtColor(template_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(2, 2, 2)
    plt.title("Test")
    plt.imshow(cv2.cvtColor(test_bgr, cv2.COLOR_BGR2RGB))
    plt.axis("off")

    plt.subplot(2, 2, 3)
    plt.title("Mask")
    plt.imshow(mask, cmap="gray")
    plt.axis("off")

    plt.subplot(2, 2, 4)
    plt.title("Clean Mask")
    plt.imshow(mask_clean, cmap="gray")
    plt.axis("off")

    plt.show()


def main():
    print("[INFO] Loading images...")
    template, test = load_images()

    print("[INFO] Processing...")
    mask = subtract_and_threshold(template, test)
    mask_clean = clean_mask(mask)

    print("[INFO] Extracting ROIs...")
    extract_rois(mask_clean, test)

    print("[INFO] Visualizing...")
    visualize(template, test, mask, mask_clean)

    print("[DONE] Milestone 1 completed successfully!")


if __name__ == "__main__":
    main()
