"""Convert MVTec class ground_truth masks to YOLO detection labels (single class 'metal_nut').

Produces directory:
  data/processed/yolo/metal_nut/images/(train|val)
  data/processed/yolo/metal_nut/labels/(train|val)

This script links/copies images and creates .txt label files for images that have masks.
"""
import os
from pathlib import Path
import cv2
import shutil
import random

CLASS_NAME = 'metal_nut'
CLASS_ID = 0

def ensure_dirs(base):
    images_train = base / 'images' / 'train'
    images_val = base / 'images' / 'val'
    labels_train = base / 'labels' / 'train'
    labels_val = base / 'labels' / 'val'
    for d in [images_train, images_val, labels_train, labels_val]:
        d.mkdir(parents=True, exist_ok=True)
    return images_train, images_val, labels_train, labels_val

def mask_to_bboxes(mask_path):
    m = cv2.imread(str(mask_path), 0)
    if m is None:
        return []
    _, thr = cv2.threshold(m, 127, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(thr, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    bboxes = []
    for cnt in contours:
        x,y,w,h = cv2.boundingRect(cnt)
        if w*h < 10:
            continue
        bboxes.append((x,y,w,h))
    return bboxes

def write_yolo_label(label_path: Path, bboxes, img_w, img_h):
    lines = []
    for (x,y,w,h) in bboxes:
        cx = (x + w/2) / img_w
        cy = (y + h/2) / img_h
        nw = w / img_w
        nh = h / img_h
        lines.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
    label_path.write_text('\n'.join(lines))

def find_corresponding_image(test_dir: Path, mask_file: Path):
    # Masks in MVTec often have stem like '000_mask' while image is '000'
    stem = mask_file.stem
    if stem.endswith('_mask'):
        img_stem = stem[:-5]
    else:
        img_stem = stem
    defect_type = mask_file.parent.name
    for ext in ['.png', '.jpg', '.jpeg']:
        candidate = test_dir / defect_type / (img_stem + ext)
        if candidate.exists():
            return candidate
    # fallback: search recursively for file matching img_stem exactly
    for p in test_dir.rglob('*'):
        if p.is_file() and img_stem == p.stem:
            return p
    return None

def convert(mvtec_class_dir: str, out_base: str = 'models/metal_nut/dataset', train_ratio: float = 0.8, seed: int = 42):
    class_dir = Path(mvtec_class_dir)
    test_dir = class_dir / 'test'
    gt_dir = class_dir / 'ground_truth'
    out_base = Path(out_base)
    images_train, images_val, labels_train, labels_val = ensure_dirs(out_base)
    # collect good images from train/good and split into train/val with empty labels
    train_good = class_dir / 'train' / 'good'
    good_imgs = []
    if train_good.exists():
        good_imgs = sorted(train_good.glob('*.png'))
    else:
        print('Warning: train/good directory not found:', train_good)

    rng = random.Random(seed)
    rng.shuffle(good_imgs)
    n_good = len(good_imgs)
    n_good_train = int(n_good * train_ratio)
    good_train = good_imgs[:n_good_train]
    good_val = good_imgs[n_good_train:]
    train_copied = 0
    val_copied = 0
    labels_train_created = 0
    labels_val_created = 0
    for img in good_train:
        dst = images_train / img.name
        shutil.copy(img, dst)
        train_copied += 1
        (labels_train / (img.stem + '.txt')).write_text('')
        labels_train_created += 1
    for img in good_val:
        dst = images_val / img.name
        shutil.copy(img, dst)
        val_copied += 1
        (labels_val / (img.stem + '.txt')).write_text('')
        labels_val_created += 1

    # process only specified defect types and prefix filenames to avoid collisions
    defect_types = ['bent', 'color', 'flip', 'scratch']
    train_copied_defects = 0
    val_copied_defects = 0
    for defect in defect_types:
        defect_gt_dir = gt_dir / defect
        defect_test_dir = test_dir / defect
        if not defect_gt_dir.exists():
            print('Warning: ground_truth dir missing for', defect)
            continue
        masks = sorted(defect_gt_dir.glob('*.png'))
        pairs = []
        for mask in masks:
            # find corresponding image in test/<defect>
            stem = mask.stem
            img_stem = stem[:-5] if stem.endswith('_mask') else stem
            img_path = None
            for ext in ('.png', '.jpg', '.jpeg'):
                p = defect_test_dir / (img_stem + ext)
                if p.exists():
                    img_path = p
                    break
            if img_path is None:
                # fallback search
                for p in test_dir.rglob('*'):
                    if p.is_file() and p.stem == img_stem:
                        img_path = p; break
            if img_path is None:
                continue
            pairs.append((img_path, mask))

        if not pairs:
            continue
        rng.shuffle(pairs)
        n = len(pairs)
        n_train = int(n * train_ratio)
        # ensure at least one train defect if possible
        if n_train < 1 and n > 0:
            n_train = 1
        # iterate and copy with new names
        for idx, (img_path, mask) in enumerate(pairs):
            is_train = idx < n_train
            out_img_dir = images_train if is_train else images_val
            out_lbl_dir = labels_train if is_train else labels_val
            ext = img_path.suffix.lower()
            out_name = f"{defect}_{idx:03d}{ext}"
            dst_img = out_img_dir / out_name
            shutil.copy(img_path, dst_img)
            if is_train:
                train_copied_defects += 1
            else:
                val_copied_defects += 1

            # compute bboxes from mask and write label with prefixed name
            bboxes = mask_to_bboxes(mask)
            im = cv2.imread(str(img_path))
            h, w = im.shape[:2] if im is not None else (0, 0)
            label_path = out_lbl_dir / (f"{defect}_{idx:03d}.txt")
            if not bboxes:
                label_path.write_text('')
            else:
                write_yolo_label(label_path, bboxes, w, h)
            if is_train:
                labels_train_created += 1
            else:
                labels_val_created += 1

    # create data.yaml at out_base/data.yaml with absolute path
    data_yaml = out_base / 'data.yaml'
    abs_path = out_base.resolve().as_posix()
    data_yaml.write_text('\n'.join([
        f"path: {abs_path}",
        "train: images/train",
        "val: images/val",
        "test: images/val",
        "",
        "names:",
        "  0: metal_nut_defect"
    ]))

    # final counts and prints
    def count_nonempty_labels(path: Path):
        cnt = 0
        for p in path.glob('*.txt'):
            try:
                if p.read_text().strip():
                    cnt += 1
            except Exception:
                pass
        return cnt

    total_train_images = sum(1 for _ in images_train.glob('*') )
    total_val_images = sum(1 for _ in images_val.glob('*') )
    train_nonempty = count_nonempty_labels(labels_train)
    val_nonempty = count_nonempty_labels(labels_val)

    print('train images total:', total_train_images)
    print('val images total:', total_val_images)
    print('train labels non-empty:', train_nonempty)
    print('val labels non-empty:', val_nonempty)
    print('data.yaml path:', data_yaml.resolve())

if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('mvtec_class_dir')
    ap.add_argument('--out', default='models/metal_nut/dataset')
    ap.add_argument('--train-ratio', type=float, default=0.8,
                    help='fraction of defect images to place into train (per defect type)')
    ap.add_argument('--seed', type=int, default=42, help='random seed for reproducible splits')
    args = ap.parse_args()
    convert(args.mvtec_class_dir, args.out, train_ratio=args.train_ratio, seed=args.seed)
