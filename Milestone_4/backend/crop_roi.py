import numpy as np

def crop_roi(image, box):
    xmin, ymin, xmax, ymax = box
    img = np.array(image)
    roi = img[ymin:ymax, xmin:xmax]
    return roi
