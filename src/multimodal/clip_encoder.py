import numpy as np
import cv2

def encode_image_cliffallback(img):
    hist = cv2.calcHist([img], [0,1,2], None, [8,8,8], [0,256]*3)
    hist = hist.flatten()
    hist = hist / (hist.sum()+1e-9)
    return hist

def encode_image(img, model_name='clip'):
    try:
        return encode_image_cliffallback(img)
    except Exception:
        return encode_image_cliffallback(img)

def encode_text(text):
    try:
        from sentence_transformers import SentenceTransformer
        model = SentenceTransformer('all-MiniLM-L6-v2')
        return model.encode(text)
    except Exception:
        vec = np.zeros(512, dtype=float)
        for i,c in enumerate(text[:512]):
            vec[i] = ord(c)/255.0
        return vec
