"""Generate a simple report for an MVTec class folder (e.g. metal_nut).

Usage:
    from src.utils.dataset_report import generate_report
    print(generate_report('data/mvtec_ad/metal_nut'))
"""
import os
from pathlib import Path
from collections import defaultdict

def generate_report(class_dir: str) -> dict:
    p = Path(class_dir)
    report = {}
    train_dir = p / 'train'
    test_dir = p / 'test'
    gt_dir = p / 'ground_truth'

    report['train_images'] = len(list(train_dir.rglob('*.png')))+len(list(train_dir.rglob('*.jpg')))
    report['test_images'] = len(list(test_dir.rglob('*.png')))+len(list(test_dir.rglob('*.jpg')))

    defect_types = []
    masks_count = 0
    defects_per_type = {}
    if gt_dir.exists():
        for d in sorted([x for x in gt_dir.iterdir() if x.is_dir()]):
            defect_types.append(d.name)
            c = len(list(d.glob('*.png')))+len(list(d.glob('*.jpg')))
            defects_per_type[d.name] = c
            masks_count += c

    report['mask_count'] = masks_count
    report['defect_types'] = defect_types
    report['defects_per_type'] = defects_per_type
    return report

if __name__ == '__main__':
    import argparse, json
    ap = argparse.ArgumentParser()
    ap.add_argument('class_dir')
    ap.add_argument('--out', help='Path to save JSON report')
    args = ap.parse_args()
    r = generate_report(args.class_dir)
    print(json.dumps(r, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps(r, indent=2))
