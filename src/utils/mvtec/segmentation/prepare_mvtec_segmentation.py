"""Prepare balanced, single-class YOLO segmentation datasets from MVTec AD."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
from pathlib import Path

import cv2


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}


def mask_to_polygons(mask_path: Path, width: int, height: int, min_area: float = 5.0):
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise ValueError(f"Không đọc được mask: {mask_path}")

    _, binary = cv2.threshold(mask, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []

    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = 0.0015 * cv2.arcLength(contour, True)
        polygon = cv2.approxPolyDP(contour, epsilon, True).reshape(-1, 2)
        if len(polygon) < 3:
            continue

        coordinates = []
        for x, y in polygon:
            coordinates.extend((
                min(max(float(x) / width, 0.0), 1.0),
                min(max(float(y) / height, 0.0), 1.0),
            ))
        polygons.append(coordinates)

    return polygons


def find_image(mask_path: Path, test_root: Path) -> Path:
    defect_type = mask_path.parent.name
    stem = mask_path.stem.removesuffix("_mask")
    for extension in IMAGE_EXTENSIONS:
        candidate = test_root / defect_type / f"{stem}{extension}"
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"Không tìm thấy ảnh tương ứng với {mask_path}")


def link_or_copy(source: Path, destination: Path):
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def write_sample(image_path: Path, mask_path: Path | None, split: str, output: Path, prefix: str):
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Không đọc được ảnh: {image_path}")

    destination_name = f"{prefix}_{image_path.stem}{image_path.suffix.lower()}"
    destination_image = output / "images" / split / destination_name
    destination_label = output / "labels" / split / f"{Path(destination_name).stem}.txt"
    link_or_copy(image_path, destination_image)

    lines = []
    if mask_path is not None:
        height, width = image.shape[:2]
        for polygon in mask_to_polygons(mask_path, width, height):
            lines.append("0 " + " ".join(f"{value:.6f}" for value in polygon))
    destination_label.parent.mkdir(parents=True, exist_ok=True)
    destination_label.write_text("\n".join(lines), encoding="utf-8")
    return bool(lines)


def prepare_product(project_root: Path, product: str, val_ratio: float, negative_ratio: float, seed: int):
    source = project_root / "data" / "mvtec_ad" / product
    output = project_root / "models" / product / "seg_dataset"
    if not source.exists():
        raise FileNotFoundError(f"Không tìm thấy dữ liệu MVTec: {source}")

    for split in ("train", "val"):
        (output / "images" / split).mkdir(parents=True, exist_ok=True)
        (output / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    train_positive: list[tuple[Path, Path]] = []
    val_positive: list[tuple[Path, Path]] = []

    for defect_dir in sorted((source / "ground_truth").iterdir()):
        if not defect_dir.is_dir():
            continue
        pairs = [(find_image(mask, source / "test"), mask) for mask in sorted(defect_dir.glob("*_mask.png"))]
        rng.shuffle(pairs)
        val_count = max(1, round(len(pairs) * val_ratio))
        val_positive.extend(pairs[:val_count])
        train_positive.extend(pairs[val_count:])

    train_good = sorted((source / "train" / "good").glob("*"))
    val_good = sorted((source / "test" / "good").glob("*"))
    train_good = [path for path in train_good if path.suffix.lower() in IMAGE_EXTENSIONS]
    val_good = [path for path in val_good if path.suffix.lower() in IMAGE_EXTENSIONS]
    rng.shuffle(train_good)
    rng.shuffle(val_good)
    train_good = train_good[: min(len(train_good), round(len(train_positive) * negative_ratio))]
    val_good = val_good[: min(len(val_good), round(len(val_positive) * negative_ratio))]

    counts = {"train_positive": 0, "val_positive": 0, "train_good": 0, "val_good": 0}
    for split, pairs in (("train", train_positive), ("val", val_positive)):
        for image_path, mask_path in pairs:
            if write_sample(image_path, mask_path, split, output, mask_path.parent.name):
                counts[f"{split}_positive"] += 1
    for split, images in (("train", train_good), ("val", val_good)):
        for image_path in images:
            write_sample(image_path, None, split, output, "good")
            counts[f"{split}_good"] += 1

    data_yaml = output / "data.yaml"
    data_yaml.write_text(
        f"path: {output.as_posix()}\ntrain: images/train\nval: images/val\ntest: images/val\n\n"
        f"names:\n  0: {product}_defect\n",
        encoding="utf-8",
    )
    summary = {"product": product, "dataset": str(output), **counts}
    (output / "dataset_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, ensure_ascii=False))
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("products", nargs="+", choices=["cable", "capsule", "metal_nut", "screw", "tile"])
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--negative-ratio", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    project_root = Path(__file__).resolve().parents[4]
    for product in args.products:
        prepare_product(project_root, product, args.val_ratio, args.negative_ratio, args.seed)


if __name__ == "__main__":
    main()
