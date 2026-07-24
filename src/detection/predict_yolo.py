"""YOLOv8 detection inference for metal_nut defect detection."""

from pathlib import Path
import cv2


DEFAULT_WEIGHTS = "models/metal_nut/weights/best.pt"


def load_yolo(weights_path: str = DEFAULT_WEIGHTS):
    """
    Load trained YOLOv8 model.

    Default:
        models/metal_nut/weights/best.pt
    """
    from ultralytics import YOLO

    weights = Path(weights_path)

    if not weights.exists():
        raise FileNotFoundError(
            f"YOLO weights not found: {weights}. "
            "Please train YOLO first or check the model path."
        )

    return YOLO(str(weights))


def detect_with_model(model, img, conf: float = 0.5, iou: float = 0.4, max_det: int = 5):
    """
    Run YOLO detection on image.

    Args:
        model: YOLO model
        img: OpenCV image, BGR
        conf: confidence threshold

    Returns:
        list of detections:
        [
            {
                "bbox": [x1, y1, x2, y2],
                "score": 0.87,
                "label": "metal_nut_defect"
            }
        ]
    """
    results = model(img, conf=conf, iou=iou, max_det=max_det, verbose=False)

    detections = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().tolist()
            score = float(box.conf[0].cpu().item())
            cls_id = int(box.cls[0].cpu().item())

            label = model.names.get(cls_id, "defect")

            detections.append({
                "bbox": [x1, y1, x2, y2],
                "score": score,
                "label": label
            })

    return detections


def detect(img, weights_path: str = DEFAULT_WEIGHTS, conf: float = 0.5, iou: float = 0.4, max_det: int = 5):
    """
    Main detection function used by Flask app.
    """
    model = load_yolo(weights_path)
    return detect_with_model(model, img, conf=conf, iou=iou, max_det=max_det)


def save_detections(image, detections, out_path):
    """
    Save image with bounding boxes.
    """
    from src.utils.visualization import draw_bboxes

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    vis = draw_bboxes(image.copy(), detections)
    cv2.imwrite(str(out_path), vis)

    return str(out_path)