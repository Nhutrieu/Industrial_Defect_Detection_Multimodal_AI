import cv2
import numpy as np

def draw_bboxes(img, detections, color=(0, 0, 255), thickness=2):
    out = img.copy()
    for d in detections:
        x1, y1, x2, y2 = map(int, d['bbox'])
        cv2.rectangle(out, (x1, y1), (x2, y2), color, thickness)
        label = f"{d.get('label','defect')} {d.get('score',0):.2f}"
        cv2.putText(out, label, (x1, y1-6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
    return out

def apply_mask(img, mask, alpha=0.5, color=(0,255,0)):
    # Ensure img has 3 channels (BGR). Convert grayscale or alpha as needed.
    im = img.copy()
    if im is None:
        raise ValueError('img is None')
    if im.ndim == 2:
        im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
    if im.shape[2] == 4:
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2BGR)

    # Convert to RGB for overlay computation
    img_rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

    # Normalize mask to 2D uint8
    m = mask
    if m is None:
        m = np.zeros(img_rgb.shape[:2], dtype='uint8')
    if m.ndim == 3:
        m = m[...,0]
    m = (m > 127).astype('uint8')

    # Resize mask if needed
    if m.shape != img_rgb.shape[:2]:
        m = cv2.resize(m, (img_rgb.shape[1], img_rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        m = (m > 0).astype('uint8')

    if m.sum() == 0:
        print('No mask pixels detected')
        # return original image (BGR) for saving with cv2
        return im

    overlay = img_rgb.astype('float32')
    # color passed is BGR tuple; convert to RGB
    color_rgb = tuple(int(c) for c in color[::-1])
    overlay[m.astype(bool)] = overlay[m.astype(bool)] * (1-alpha) + np.array(color_rgb, dtype='float32')*(alpha)
    overlay = overlay.astype('uint8')
    # convert back to BGR for cv2.imwrite compatibility
    overlay_bgr = cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR)
    return overlay_bgr


def build_segmentation_heatmap(img, probability, max_alpha=0.68):
    """Overlay a JET heatmap only where the model reports anomaly evidence."""
    if img is None:
        raise ValueError("img is None")

    prob = np.asarray(probability, dtype=np.float32)
    if prob.ndim == 3:
        prob = prob[..., 0]
    if prob.shape != img.shape[:2]:
        prob = cv2.resize(prob, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_LINEAR)
    prob = np.nan_to_num(prob, nan=0.0, posinf=1.0, neginf=0.0)
    prob = np.clip(prob, 0.0, 1.0)

    if not np.any(prob > 0):
        return img.copy()

    colored = cv2.applyColorMap((prob * 255).astype(np.uint8), cv2.COLORMAP_JET)
    alpha = (prob * max_alpha)[..., None]
    blended = img.astype(np.float32) * (1.0 - alpha) + colored.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)
