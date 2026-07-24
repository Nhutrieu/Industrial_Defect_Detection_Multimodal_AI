import os
import cv2
import numpy as np
import torch
from pathlib import Path
import argparse

from .unet_model import UNet
from ..utils.visualization import apply_mask


def load_unet(checkpoint_path=None, device="cpu"):
    model = UNet()

    if checkpoint_path and os.path.exists(checkpoint_path):
        try:
            state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        except TypeError:
            state = torch.load(checkpoint_path, map_location=device)

        model.load_state_dict(state)

    model.to(device)
    model.eval()
    return model


def predict_prob_with_model(model, img):
    original_h, original_w = img.shape[:2]

    img_in = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    img_in = cv2.resize(img_in, (256, 256))
    img_in = img_in.astype("float32") / 255.0
    img_in = np.transpose(img_in, (2, 0, 1))[None, ...]

    x = torch.tensor(img_in, dtype=torch.float32)
    x = x.to(next(model.parameters()).device)

    with torch.no_grad():
        out = model(x)

        # Nếu model chưa sigmoid ở cuối thì sigmoid tại đây
        prob = out[0, 0].cpu().numpy()

    prob = cv2.resize(
        prob,
        (original_w, original_h),
        interpolation=cv2.INTER_LINEAR
    )

    return prob


def prob_to_mask(prob, threshold=0.3):
    mask = (prob > threshold).astype("uint8") * 255
    return mask


def heuristic_mask(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    if th.mean() < 128:
        th = 255 - th

    return (th > 127).astype("uint8") * 255


def predict(img, checkpoint_path=None, device="cpu", threshold=0.3):
    try:
        model = load_unet(checkpoint_path, device=device)
        prob = predict_prob_with_model(model, img)
        mask = prob_to_mask(prob, threshold=threshold)
        return mask
    except Exception as e:
        print("U-Net predict failed, fallback heuristic:", e)
        return heuristic_mask(img)


def save_mask(mask, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), mask)


def save_prob_map(prob, out_path):
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prob_norm = np.clip(prob * 255, 0, 255).astype("uint8")
    cv2.imwrite(str(out_path), prob_norm)


def _process_file(model, img_path: Path, out_dir: Path, threshold=0.3):
    img = cv2.imread(str(img_path))

    if img is None:
        print("Cannot read image:", img_path)
        return []

    prob = predict_prob_with_model(model, img)

    print("prob.min =", float(prob.min()))
    print("prob.max =", float(prob.max()))
    print("prob.mean =", float(prob.mean()))
    print("threshold =", threshold)

    mask = prob_to_mask(prob, threshold=threshold)

    print("mask unique =", np.unique(mask))
    print("mask pixels =", np.count_nonzero(mask > 0))

    if np.count_nonzero(mask > 0) == 0:
        print("No mask pixels detected")
    else:
        print("Mask detected successfully")

    sub = out_dir / img_path.stem
    sub.mkdir(parents=True, exist_ok=True)

    orig_out = sub / "original.png"
    prob_out = sub / "prob_map.png"
    mask_out = sub / "pred_mask.png"
    overlay_out = sub / "overlay.png"

    cv2.imwrite(str(orig_out), img)
    save_prob_map(prob, prob_out)

    m_save = (mask > 127).astype("uint8") * 255
    cv2.imwrite(str(mask_out), m_save)

    overlay = apply_mask(img, (m_save > 0).astype("uint8"))
    cv2.imwrite(str(overlay_out), overlay)

    return [orig_out, prob_out, mask_out, overlay_out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="models/metal_nut/segmentation/unet_best.pth")
    ap.add_argument("--source", required=True, help="image file or directory")
    ap.add_argument("--out", default="models/metal_nut/segmentation/results")
    ap.add_argument("--device", default=None, help="cuda or cpu")
    ap.add_argument("--threshold", type=float, default=0.3)

    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    if not Path(args.model).exists():
        raise FileNotFoundError(f"Model not found: {args.model}")

    model = load_unet(args.model, device=device)

    src = Path(args.source)
    saved = []

    if src.is_file():
        saved = _process_file(model, src, out_dir, threshold=args.threshold)

    elif src.is_dir():
        imgs = [
            p for p in src.iterdir()
            if p.suffix.lower() in (".png", ".jpg", ".jpeg")
        ]

        for p in imgs:
            out_paths = _process_file(model, p, out_dir, threshold=args.threshold)
            print("Saved:", ", ".join(str(x) for x in out_paths))

    else:
        raise RuntimeError("source not found: " + str(src))

    if saved:
        print("Saved:", ", ".join(str(x) for x in saved))


if __name__ == "__main__":
    main()