
from pathlib import Path
import cv2
import shutil
import random


# =====================================================
# CONFIG
# =====================================================

# YOLO class ID.
# Since we only need PASS / FAIL inspection,
# all capsule defects are grouped into one class.
CLASS_ID = 0
CLASS_NAME = "capsule_defect"


# Defect folders in MVTec AD capsule
DEFECT_TYPES = [
    "crack",
    "faulty_imprint",
    "poke",
    "scratch",
    "squeeze"
]


def ensure_dirs(base):
    """
    Create YOLO dataset folder structure.

    YOLO detection format:
        images/train
        images/val
        labels/train
        labels/val

    Input:
        base:
            Output dataset folder.

    Output:
        images_train, images_val, labels_train, labels_val
    """

    images_train = base / "images" / "train"
    images_val = base / "images" / "val"
    labels_train = base / "labels" / "train"
    labels_val = base / "labels" / "val"

    for folder in [
        images_train,
        images_val,
        labels_train,
        labels_val
    ]:
        folder.mkdir(parents=True, exist_ok=True)

    return images_train, images_val, labels_train, labels_val


def mask_to_bboxes(mask_path, min_area=10):
    """
    Convert one binary ground truth mask into bounding boxes.

    MVTec mask:
        white pixels = defect region
        black pixels = normal background

    Steps:
        1. Read mask as grayscale.
        2. Threshold mask to binary.
        3. Find contours.
        4. Convert each contour into bounding box.

    Input:
        mask_path:
            Path to ground truth mask.

        min_area:
            Ignore very small noise regions.

    Output:
        List of bounding boxes:
            [(x, y, w, h), ...]
    """

    mask = cv2.imread(str(mask_path), 0)

    if mask is None:
        return []

    # Convert grayscale mask to binary mask.
    _, binary = cv2.threshold(
        mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Find external defect regions.
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    bboxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Remove very small noise.
        if w * h < min_area:
            continue

        bboxes.append((x, y, w, h))

    return bboxes


def write_yolo_label(label_path, bboxes, img_w, img_h):
    """
    Write YOLO detection labels.

    YOLO format:
        class_id x_center y_center width height

    Input:
        label_path:
            Output .txt label file.

        bboxes:
            List of bounding boxes:
                [(x, y, w, h), ...]

        img_w, img_h:
            Original image width and height.
    """

    lines = []

    for x, y, w, h in bboxes:
        x_center = (x + w / 2) / img_w
        y_center = (y + h / 2) / img_h
        norm_w = w / img_w
        norm_h = h / img_h

        lines.append(
            f"{CLASS_ID} "
            f"{x_center:.6f} "
            f"{y_center:.6f} "
            f"{norm_w:.6f} "
            f"{norm_h:.6f}"
        )

    label_path.write_text(
        "\n".join(lines),
        encoding="utf-8"
    )


def find_image_for_mask(defect_test_dir, mask_path):
    """
    Find the image corresponding to one MVTec mask.

    MVTec naming:
        mask:
            000_mask.png

        image:
            000.png

    Input:
        defect_test_dir:
            Folder containing test images of one defect type.

        mask_path:
            Path to mask file.

    Output:
        Corresponding image path if found, otherwise None.
    """

    stem = mask_path.stem

    if stem.endswith("_mask"):
        img_stem = stem[:-5]
    else:
        img_stem = stem

    for ext in [".png", ".jpg", ".jpeg"]:
        candidate = defect_test_dir / f"{img_stem}{ext}"

        if candidate.exists():
            return candidate

    return None


def convert(
    mvtec_class_dir,
    out_base="models/capsule/dataset",
    train_ratio=0.8,
    seed=42
):
    """
    Main converter function.

    Input:
        mvtec_class_dir:
            Path to MVTec capsule folder.
            Example:
                data/mvtec_ad/capsule

        out_base:
            Output YOLO dataset folder.
            Default:
                models/capsule/dataset

        train_ratio:
            Train/validation split ratio.
            Default:
                0.8

        seed:
            Random seed for reproducible split.
            Default:
                42

    Output:
        YOLO detection dataset and data.yaml.
    """

    class_dir = Path(mvtec_class_dir)

    # MVTec AD folder structure
    test_dir = class_dir / "test"
    gt_dir = class_dir / "ground_truth"
    train_good_dir = class_dir / "train" / "good"

    out_base = Path(out_base)

    images_train, images_val, labels_train, labels_val = ensure_dirs(out_base)

    rng = random.Random(seed)

    train_count = 0
    val_count = 0
    train_nonempty_labels = 0
    val_nonempty_labels = 0

    # =================================================
    # PART 1: Process good images
    #
    # Good images have no defects.
    # Therefore their YOLO label files are empty.
    # =================================================

    good_imgs = []

    if train_good_dir.exists():
        good_imgs = sorted(train_good_dir.glob("*.png"))
    else:
        print("Warning: train/good directory not found:", train_good_dir)

    rng.shuffle(good_imgs)

    n_good_train = int(len(good_imgs) * train_ratio)

    good_train = good_imgs[:n_good_train]
    good_val = good_imgs[n_good_train:]

    for img_path in good_train:
        output_name = f"good_{img_path.name}"

        shutil.copy(
            img_path,
            images_train / output_name
        )

        label_path = labels_train / f"good_{img_path.stem}.txt"

        # Empty label means this is a normal / non-defect image.
        label_path.write_text(
            "",
            encoding="utf-8"
        )

        train_count += 1

    for img_path in good_val:
        output_name = f"good_{img_path.name}"

        shutil.copy(
            img_path,
            images_val / output_name
        )

        label_path = labels_val / f"good_{img_path.stem}.txt"

        # Empty label means this is a normal / non-defect image.
        label_path.write_text(
            "",
            encoding="utf-8"
        )

        val_count += 1

    # =================================================
    # PART 2: Process defect images and masks
    #
    # Defect images:
    #     test/<defect_type>/<image>.png
    #
    # Ground truth masks:
    #     ground_truth/<defect_type>/<image>_mask.png
    # =================================================

    for defect in DEFECT_TYPES:
        defect_test_dir = test_dir / defect
        defect_gt_dir = gt_dir / defect

        if not defect_test_dir.exists():
            print("Warning: test dir missing for", defect)
            continue

        if not defect_gt_dir.exists():
            print("Warning: ground_truth dir missing for", defect)
            continue

        masks = sorted(defect_gt_dir.glob("*.png"))

        pairs = []

        for mask_path in masks:
            img_path = find_image_for_mask(
                defect_test_dir,
                mask_path
            )

            if img_path is None:
                print("Warning: image not found for mask:", mask_path)
                continue

            pairs.append((img_path, mask_path))

        if not pairs:
            print("Warning: no image-mask pairs found for", defect)
            continue

        rng.shuffle(pairs)

        n_train = int(len(pairs) * train_ratio)

        # If a defect folder has very few images,
        # make sure at least one image goes into training.
        if n_train < 1 and len(pairs) > 0:
            n_train = 1

        for idx, (img_path, mask_path) in enumerate(pairs):
            is_train = idx < n_train

            output_img_dir = images_train if is_train else images_val
            output_label_dir = labels_train if is_train else labels_val

            output_name = f"{defect}_{idx:03d}{img_path.suffix.lower()}"

            shutil.copy(
                img_path,
                output_img_dir / output_name
            )

            img = cv2.imread(str(img_path))

            if img is None:
                print("Warning: cannot read image:", img_path)
                continue

            img_h, img_w = img.shape[:2]

            bboxes = mask_to_bboxes(mask_path)

            label_path = output_label_dir / f"{defect}_{idx:03d}.txt"

            if bboxes:
                write_yolo_label(
                    label_path,
                    bboxes,
                    img_w,
                    img_h
                )

                if is_train:
                    train_nonempty_labels += 1
                else:
                    val_nonempty_labels += 1
            else:
                label_path.write_text(
                    "",
                    encoding="utf-8"
                )

            if is_train:
                train_count += 1
            else:
                val_count += 1

    # =================================================
    # PART 3: Create data.yaml for YOLOv8
    # =================================================

    data_yaml = out_base / "data.yaml"
    abs_path = out_base.resolve().as_posix()

    data_yaml.write_text(
        "\n".join([
            f"path: {abs_path}",
            "train: images/train",
            "val: images/val",
            "test: images/val",
            "",
            "names:",
            f"  0: {CLASS_NAME}"
        ]),
        encoding="utf-8"
    )

    # =================================================
    # PART 4: Print summary
    # =================================================

    print("Convert capsule dataset done!")
    print("Product: capsule")
    print("Output:", out_base.resolve())
    print("train images total:", train_count)
    print("val images total:", val_count)
    print("train labels non-empty:", train_nonempty_labels)
    print("val labels non-empty:", val_nonempty_labels)
    print("data.yaml path:", data_yaml.resolve())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert MVTec capsule dataset to YOLO detection format"
    )

    parser.add_argument(
        "mvtec_class_dir",
        help="Path to MVTec capsule folder, example: data/mvtec_ad/capsule"
    )

    parser.add_argument(
        "--out",
        default="models/capsule/dataset",
        help="Output YOLO dataset directory"
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="Train split ratio"
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed"
    )

    args = parser.parse_args()

    convert(
        args.mvtec_class_dir,
        out_base=args.out,
        train_ratio=args.train_ratio,
        seed=args.seed
    )


# =====================================================
# HOW TO RUN
# =====================================================
#
# 1. Convert Capsule dataset:
#
# python .\src\utils\mvtec\detection\convert_mvtec_capsule_to_yolo.py data\mvtec_ad\capsule --out models\capsule\dataset
#
# 2. Train YOLOv8 Detection:
#
# yolo detect train `
# model=yolov8n.pt `
# data=models/capsule/dataset/data.yaml `
# imgsz=640 `
# epochs=100 `
# batch=8 `
# workers=4 `
# cache=True `
# project=models/capsule/train_logs `
# name=train_full
#
# 3. Copy best weight:
#
# mkdir models\capsule\weights
#
# copy `
# models\capsule\train_logs\train_full\weights\best.pt `
# models\capsule\weights\
#
# 4. Test good images:
#
# yolo detect predict `
# model=models/capsule/weights/best.pt `
# source=data/mvtec_ad/capsule/test/good `
# imgsz=640 `
# conf=0.5
#
# 5. Test defect images:
#
# yolo detect predict `
# model=models/capsule/weights/best.pt `
# source=data/mvtec_ad/capsule/test/crack `
# imgsz=640 `
# conf=0.5
#
# =====================================================