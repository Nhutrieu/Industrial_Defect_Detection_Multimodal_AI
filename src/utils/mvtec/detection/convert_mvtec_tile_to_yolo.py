
from pathlib import Path
import cv2
import shutil
import random


# =====================================================
# CONFIG
# =====================================================

CLASS_ID = 0
CLASS_NAME = "tile_defect"


# Danh sách defect folder của MVTec AD tile.
# Nếu máy Ngêu thiếu defect nào thì script sẽ warning và bỏ qua.
DEFECT_TYPES = [
    "crack",
    "glue_strip",
    "gray_stroke",
    "oil",
    "rough"
]


def ensure_dirs(base):
    """
    Create YOLO dataset folder structure.

    YOLO format:
        images/train
        images/val
        labels/train
        labels/val

    Input:
        base:
            Output dataset folder.
            Example:
                models/tile/dataset

    Output:
        Tuple of created folders:
            images_train, images_val, labels_train, labels_val
    """

    images_train = base / "images" / "train"
    images_val = base / "images" / "val"
    labels_train = base / "labels" / "train"
    labels_val = base / "labels" / "val"

    for folder in [images_train, images_val, labels_train, labels_val]:
        folder.mkdir(parents=True, exist_ok=True)

    return images_train, images_val, labels_train, labels_val


def mask_to_bboxes(mask_path):
    """
    Convert one binary ground truth mask to bounding boxes.

    MVTec mask meaning:
        White area = defect area
        Black area = normal background

    This function:
        1. Reads mask as grayscale.
        2. Converts it to binary.
        3. Finds contours.
        4. Converts contours to bounding boxes.

    Input:
        mask_path:
            Path to one mask file.

    Output:
        List of bounding boxes:
            [(x, y, w, h), ...]
    """

    mask = cv2.imread(str(mask_path), 0)

    if mask is None:
        return []

    # Convert mask to binary image.
    # Pixel > 127 becomes white, otherwise black.
    _, binary = cv2.threshold(
        mask,
        127,
        255,
        cv2.THRESH_BINARY
    )

    # Find external contours of defect regions.
    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    bboxes = []

    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)

        # Ignore very tiny noise regions.
        # Tile cracks may be thin, so threshold should not be too high.
        if w * h < 10:
            continue

        bboxes.append((x, y, w, h))

    return bboxes


def write_yolo_label(label_path, bboxes, img_w, img_h):
    """
    Write bounding boxes to YOLO label format.

    YOLO label format:
        class_id x_center y_center width height

    Important:
        x_center, y_center, width, height must be normalized
        to range 0 -> 1.

    Example:
        0 0.523438 0.481250 0.120312 0.043750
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


def convert(
    mvtec_class_dir,
    out_base="models/tile/dataset",
    train_ratio=0.8,
    seed=42
):
    """
    Main convert function.

    Input:
        mvtec_class_dir:
            Path to MVTec tile folder.
            Example:
                data/mvtec_ad/tile

        out_base:
            Output YOLO dataset folder.
            Default:
                models/tile/dataset

        train_ratio:
            Ratio for train/validation split.
            Default:
                0.8

        seed:
            Random seed for reproducible splitting.
            Default:
                42

    Output:
        YOLO dataset folder and data.yaml.
    """

    class_dir = Path(mvtec_class_dir)

    # MVTec folder structure:
    #     train/good
    #     test/<defect_type>
    #     ground_truth/<defect_type>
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
    # PART 1: Process normal images
    #
    # Good images do not have defects.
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

    for img in good_train:
        # Prefix with "good_" to avoid filename collision
        # with defect images.
        output_name = f"good_{img.name}"

        shutil.copy(
            img,
            images_train / output_name
        )

        # Empty label means no defect.
        label_name = f"good_{img.stem}.txt"

        (labels_train / label_name).write_text(
            "",
            encoding="utf-8"
        )

        train_count += 1

    for img in good_val:
        output_name = f"good_{img.name}"

        shutil.copy(
            img,
            images_val / output_name
        )

        label_name = f"good_{img.stem}.txt"

        (labels_val / label_name).write_text(
            "",
            encoding="utf-8"
        )

        val_count += 1

    # =================================================
    # PART 2: Process defect images
    #
    # Defect images:
    #     test/<defect_type>/<image>.png
    #
    # Ground truth masks:
    #     ground_truth/<defect_type>/<image>_mask.png
    #
    # Each mask is converted to one or more YOLO boxes.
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
            # MVTec mask file is often:
            #     000_mask.png
            #
            # Corresponding image is:
            #     000.png
            stem = mask_path.stem

            if stem.endswith("_mask"):
                img_stem = stem[:-5]
            else:
                img_stem = stem

            img_path = None

            for ext in [".png", ".jpg", ".jpeg"]:
                candidate = defect_test_dir / f"{img_stem}{ext}"

                if candidate.exists():
                    img_path = candidate
                    break

            if img_path is None:
                print("Warning: image not found for mask:", mask_path)
                continue

            pairs.append((img_path, mask_path))

        if not pairs:
            print("Warning: no image-mask pairs found for", defect)
            continue

        rng.shuffle(pairs)

        n_train = int(len(pairs) * train_ratio)

        # If defect folder has very few images,
        # make sure at least one image goes to train.
        if n_train < 1 and len(pairs) > 0:
            n_train = 1

        for idx, (img_path, mask_path) in enumerate(pairs):
            is_train = idx < n_train

            output_img_dir = images_train if is_train else images_val
            output_label_dir = labels_train if is_train else labels_val

            # Prefix filename with defect name to avoid duplicates.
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

            # Convert mask to bounding boxes.
            bboxes = mask_to_bboxes(mask_path)

            label_name = f"{defect}_{idx:03d}.txt"
            label_path = output_label_dir / label_name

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
                # Empty label if mask has no usable bbox.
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
    #
    # YOLOv8 uses data.yaml to know:
    #     - dataset path
    #     - train image folder
    #     - validation image folder
    #     - class names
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

    print("Convert tile dataset done!")
    print("train images total:", train_count)
    print("val images total:", val_count)
    print("train labels non-empty:", train_nonempty_labels)
    print("val labels non-empty:", val_nonempty_labels)
    print("data.yaml path:", data_yaml.resolve())


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Convert MVTec tile dataset to YOLO format"
    )

    parser.add_argument(
        "mvtec_class_dir",
        help="Path to MVTec tile folder, example: data/mvtec_ad/tile"
    )

    parser.add_argument(
        "--out",
        default="models/tile/dataset",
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
        args.out,
        train_ratio=args.train_ratio,
        seed=args.seed
    )

