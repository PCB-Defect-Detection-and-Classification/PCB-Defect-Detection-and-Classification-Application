import cv2
import os

def extract_roi(clean_mask, test_img, save_dir, cls, tpl_id):
    contours, _ = cv2.findContours(clean_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    os.makedirs(save_dir, exist_ok=True)

    output = cv2.cvtColor(test_img, cv2.COLOR_GRAY2BGR)

    for i, cnt in enumerate(contours):
        x,y,w,h = cv2.boundingRect(cnt)
        cv2.rectangle(output, (x,y), (x+w,y+h), (0,255,0), 2)
        roi = test_img[y:y+h, x:x+w]
        cv2.imwrite(f"{save_dir}/{tpl_id}_{cls}_{i}.png", roi)

    return output
