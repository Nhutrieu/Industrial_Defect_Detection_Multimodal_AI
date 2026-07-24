"""Unified segmentation inference for the web inspection pipeline."""

from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path

import cv2
import numpy as np


DEFAULT_SEGMENTATION_CONFIDENCE = {
    "cable": 0.05,
    "capsule": 0.04,
    "metal_nut": 0.15,
    "screw": 0.05,
    "tile": 0.15,
}


@dataclass
class SegmentationResult:
    mask: np.ndarray
    probability: np.ndarray
    source: str
    is_fallback: bool = False


def bbox_mask(shape, detections):
    """Create a safe binary fallback mask from detection boxes."""
    h, w = shape[:2]
    mask = np.zeros((h, w), dtype=np.uint8)

    for detection in detections or []:
        box = detection.get("bbox")
        if not box or len(box) != 4:
            continue
        x1, y1, x2, y2 = (int(round(value)) for value in box)
        x1, x2 = sorted((max(0, min(x1, w)), max(0, min(x2, w))))
        y1, y2 = sorted((max(0, min(y1, h)), max(0, min(y2, h))))
        if x2 > x1 and y2 > y1:
            mask[y1:y2, x1:x2] = 255

    return mask


def probability_from_binary_mask(mask):
    """Turn a binary fallback mask into a smooth concentration map."""
    binary = (mask > 0).astype(np.uint8)
    if not binary.any():
        return np.zeros(mask.shape[:2], dtype=np.float32)

    distance = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    maximum = float(distance.max())
    if maximum > 0:
        distance /= maximum
    return cv2.GaussianBlur(distance.astype(np.float32), (0, 0), sigmaX=7)


@lru_cache(maxsize=5)
def _load_yolo_segmentation(weights_path):
    from ultralytics import YOLO

    return YOLO(weights_path)


def _predict_yolo_segmentation(img, weights_path, confidence):
    model = _load_yolo_segmentation(str(weights_path))
    results = model.predict(
        img,
        conf=confidence,
        retina_masks=True,
        max_det=20,
        verbose=False,
    )

    h, w = img.shape[:2]
    probability = np.zeros((h, w), dtype=np.float32)
    combined_mask = np.zeros((h, w), dtype=np.uint8)
    for result in results:
        if result.masks is None:
            continue
        masks = result.masks.data.detach().cpu().numpy()
        scores = (
            result.boxes.conf.detach().cpu().numpy()
            if result.boxes is not None
            else np.ones(len(masks), dtype=np.float32)
        )
        for instance_mask, score in zip(masks, scores):
            resized = cv2.resize(instance_mask, (w, h), interpolation=cv2.INTER_LINEAR)
            probability = np.maximum(probability, resized.astype(np.float32) * float(score))
            combined_mask[resized >= 0.5] = 255

    return combined_mask, probability


def predict_segmentation(img, product_name, detections, quality="FAIL"):
    """Return the best available real mask, with an explicit bbox fallback."""
    h, w = img.shape[:2]
    if quality != "FAIL" or not detections:
        empty = np.zeros((h, w), dtype=np.uint8)
        return SegmentationResult(empty, empty.astype(np.float32), "no_defect")

    project_root = Path(__file__).resolve().parents[2]

    try:
        if product_name in {"cable", "capsule", "metal_nut", "screw", "tile"}:
            env_prefix = product_name.upper()
            configured = os.environ.get(f"{env_prefix}_SEG_WEIGHTS")
            candidates = [
                Path(configured) if configured else None,
                project_root / f"models/{product_name}/seg_weights/best.pt",
            ]
            if product_name == "tile":
                candidates.extend((
                    project_root / "models/tile/seg_dataset/weights/best.pt",
                    project_root / "models/tile/seg_train_logs/train_real_mask/weights/best.pt",
                ))
            weights = next((path for path in candidates if path and path.exists()), None)
            if weights:
                default_confidence = DEFAULT_SEGMENTATION_CONFIDENCE.get(product_name, 0.15)
                confidence = float(os.environ.get(
                    f"{env_prefix}_SEG_CONF",
                    str(default_confidence),
                ))
                mask, probability = _predict_yolo_segmentation(img, weights, confidence)
                if mask.any():
                    return SegmentationResult(mask, probability, "yolov8_seg")

    except Exception as exc:
        # Detection must remain usable if a segmentation checkpoint is incomplete.
        print(f"Segmentation failed for {product_name}; using bbox fallback: {exc}")

    mask = bbox_mask(img.shape, detections)
    probability = probability_from_binary_mask(mask)
    return SegmentationResult(mask, probability, "bbox_fallback", is_fallback=True)
