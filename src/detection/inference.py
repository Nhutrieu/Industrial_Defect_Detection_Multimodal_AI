"""Simple inference helper to run a trained YOLOv8 model on an image and print results."""
import cv2
from pathlib import Path

def load_model(weights_path: str = None):
    try:
        from ultralytics import YOLO
    except Exception:
        raise RuntimeError('ultralytics package is required for inference')
    if weights_path and Path(weights_path).exists():
        return YOLO(weights_path)
    # fallback to pretrained
    return YOLO('yolov8n.pt')

def infer_image(model, img_path: str, conf_thres=0.25):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(img_path)
    results = model(img)
    outputs = []
    for r in results:
        for b in r.boxes:
            xyxy = b.xyxy[0].cpu().numpy().tolist()
            conf = float(b.conf[0].cpu().numpy())
            cls = int(b.cls[0].cpu().numpy())
            outputs.append({'bbox': [int(x) for x in xyxy], 'confidence': conf, 'class': cls})
    return outputs

def pretty_print(outputs):
    for o in outputs:
        print(f"Class: {o['class']} Confidence: {o['confidence']:.3f} BBox: {o['bbox']}")

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('image')
    ap.add_argument('--weights', default='models/metal_nut/weights/best.pt')
    args = ap.parse_args()
    model = load_model(args.weights)
    outs = infer_image(model, args.image)
    pretty_print(outs)
