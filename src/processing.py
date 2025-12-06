import cv2
import numpy as np

def subtract_and_threshold(template, test):
    diff = cv2.absdiff(test, template)
    _, thresh = cv2.threshold(diff, 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3,3))
    clean = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel)

    return diff, thresh, clean
