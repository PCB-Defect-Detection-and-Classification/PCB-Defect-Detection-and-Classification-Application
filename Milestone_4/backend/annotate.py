import cv2
import numpy as np

def draw_bbox(image, box, label, conf):
    img = np.array(image)
    xmin, ymin, xmax, ymax = box

    cv2.rectangle(img, (xmin, ymin), (xmax, ymax), (0,255,0), 2)
    cv2.putText(
        img,
        f"{label} ({conf*100:.2f}%)",
        (xmin, ymin - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0,255,0),
        2
    )
    return img

