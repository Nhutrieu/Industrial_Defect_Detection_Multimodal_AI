import cv2
import numpy as np

def load_image(path, color=True):
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(path)
    if not color:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return img

def resize_image(img, size=(512, 512)):
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)

def normalize(img):
    img = img.astype('float32') / 255.0
    return img
